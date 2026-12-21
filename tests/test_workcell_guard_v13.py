"""Offline acceptance fixtures from the 2026-12-19 incident. No bus or serial I/O."""
import json
from pathlib import Path
from types import SimpleNamespace
import threading
import time
from unittest.mock import Mock

import numpy as np
import pytest

from rebot_calib_plugins.plugin_entry import _build_pinocchio_model
from rebot_calib_plugins.two_stage_sysid import MuJoCoSelfCollisionChecker, build_static_safe_tour
from rebot_calib_plugins.tactile_calib import run_tactile_check
from rebot_contracts import ControlMode, TactileFrame, get_hub_root, load_profile, v13
from rebot_contracts.workspace import RightWall
from rebot_grasp_plugins.force_policy import ForcePolicyMapper
from rebot_rt_daemon.backends import RealB601RSBackend
from rebot_rt_daemon.daemon import ReBotRTDaemon
from rebot_rt_daemon.tactile_guard import TactileGraspGuard


@pytest.fixture
def profile():
    return load_profile(get_hub_root()/"configs/profiles/b601_rs_workstation.yaml")


def test_original_incident_and_replanned_tour(profile):
    robot = profile.primary_robot()
    dyn = _build_pinocchio_model(robot)
    checker = MuJoCoSelfCollisionChecker(dyn, robot.assets.mjcf, safety_cfg=robot.safety_shield)
    poses = [
        [1.234,1.756,.603,1.294,1.174,.666],
        [1.227,2.067,1.567,-1.061,1.258,-.412],
        [1.227,2.167,1.667,-.961,1.358,-.412],
        [1.227,2.267,1.767,-.861,1.458,-.412],
    ]
    for q in poses:
        assert min(checker.wall.clearances(q)) < 0
        assert checker.violation(q, extra_safety=False)
    assert dyn.fk_and_jacobian(np.array(poses[1]))[0][1] > -.30
    # The added cable/mount proxy can be even farther right than the physical link.
    assert checker.wall.clearances(poses[1])[checker.wall.names.index("link4")] == pytest.approx(-.1151, abs=.001)
    _, plan = build_static_safe_tour(dyn, mjcf_path=robot.assets.mjcf, num_poses=40,
                                    bidirectional=True, safety_cfg=robot.safety_shield)
    assert plan["base_regressor_rank"] == 10 and len(plan["visits"]) == 80
    checker.wall.require_path(robot.home_joints_rad, [v[k] for v in plan["visits"]
                              for k in ("via_q", "pre_q", "target_q") if v.get(k)])


def test_safe_endpoints_with_unsafe_interior(profile):
    wall = RightWall.from_robot(profile.primary_robot())
    a = np.array([.67,.28,2.07,.05,1.03,-.13])
    b = np.array([1.15,1.65,.34,-1.23,-.54,-.31])
    assert min(wall.clearances(a)) > .07 and min(wall.clearances(b)) > .07
    assert min(wall.clearances((a+b)/2)) < 0
    assert not wall.segment_safe(a,b)
    with pytest.raises(ValueError, match="right_wall"):
        wall.require_path(a,[b])


def test_physical_acceptance_required_before_can(profile, monkeypatch, tmp_path):
    monkeypatch.setenv("REBOT_ASSETS_ROOT", str(tmp_path))
    robot = profile.primary_robot()
    wall = RightWall.from_robot(robot)
    backend = RealB601RSBackend(robot)
    backend.connect = Mock(side_effect=AssertionError("must not touch CAN"))
    assert not wall.check_acceptance(robot)
    with pytest.raises(RuntimeError, match="RT 服务"):
        backend.enable()
    f = tmp_path/"calibrations"/robot.robot_id/"right_wall_acceptance.json"
    f.parent.mkdir(parents=True)
    rec = dict(signature=wall.signature, minus_y_confirmed=True, envelope_confirmed=True,
               loaded_stop_verified=True, margin_m=.03, latency_s=.04, min_decel_rad_s2=2.)
    f.write_text(json.dumps(rec))
    assert wall.check_acceptance(robot)
    for override in (dict(signature="other"),dict(margin_m=.005),dict(loaded_stop_verified=False),
                     dict(min_decel_rad_s2=float("inf"))):
        f.write_text(json.dumps(rec | override))
        assert not wall.check_acceptance(robot)
    backend.connect.assert_not_called()


@pytest.mark.parametrize("mode",[ControlMode.FREE_TEACH, ControlMode.CARTESIAN_IMPEDANCE,
                                 ControlMode.POLICY_STREAM, ControlMode.TRAJ_TRACK, ControlMode.TCP_PIVOT])
def test_final_guard_blocks_outward_motion(profile,mode,tmp_path,monkeypatch):
    monkeypatch.setenv("REBOT_ASSETS_ROOT", str(tmp_path))
    rt = ReBotRTDaemon(profile, backend_override="mock", socket_path=tmp_path/"guard.sock",
                        enable_keyboard_evdev=False)
    rt.backend.connect()
    try:
        rt.enable_motors()
        rt.acquire_lease("vision_grasp_test", mode)
        rt.backend.dq[0] = 3.4
        rt._control_step(.005)
        status = rt.get_safety_status()
        assert status.estop_latched and "right_wall" in status.estop_source
        assert status.right_clearance_m > 0 and status.predicted_clearance_m < 0
        with pytest.raises(RuntimeError):
            rt.request_safe_home()
        with pytest.raises(RuntimeError):
            rt.enable_motors()
    finally:
        rt.backend.disable(force=True)
        rt.stop()


def test_v13_adc_and_legacy_are_separate():
    assert v13.GAINS == (.8561,1.1681)
    assert [r["raw"][0] for r in v13.LEVELS.values()] == [320,510,1550,4710,6920,10160]
    for tier, record in v13.LEVELS.items():
        plan = ForcePolicyMapper(v13=True).synthesize(requested_tier=tier, surface_friction="slippery")
        assert (plan.target_force_adc, plan.max_peak_taxel_adc, plan.max_hold_force_adc) == record["effective"]
        assert plan.max_escalations == 0
    assert v13.LEVELS["L6_firm"]["effective"] == (8000,1300,12800)
    assert ForcePolicyMapper().synthesize(requested_tier="L4_standard").target_force_adc == 1550


def test_v13_no_duplicate_step_or_blind_fallback():
    guard = TactileGraspGuard()
    guard.v13_enabled = guard.require_verified = True
    f = TactileFrame(seq=1,v13_verified=True)
    first = guard.step(f,200.)
    assert first.gripper_deg_cmd < 200.
    guard.set_tier("L4_standard")
    assert guard.step(f, first.gripper_deg_cmd).gripper_deg_cmd == first.gripper_deg_cmd
    for change in (dict(v13_verified=False),dict(sensor_ok=False),dict(peak_cell_adc=1300),
                   dict(monotonic_ns=1),dict(total_force_adc=4710,left_force_adc=4710),dict(slip_detected=True)):
        f = TactileFrame(seq=f.seq+1, **{"v13_verified":True, **change})
        dec = guard.step(f,100.)
        assert dec.gripper_deg_cmd >= 100. and not dec.settled and not dec.slip_escalated


def test_v13_slip_axes_and_force_drop():
    for kw in (dict(cop_left_rc=(2.,3.5)),dict(cop_right_rc=(1.5,3.9)),dict(total_force_adc=740)):
        detector = v13.SlipMonitor()
        f = TactileFrame(total_force_adc=1000)
        assert not detector.update(f)
        assert not detector.update(f.model_copy(update=kw))
        assert detector.update(f.model_copy(update=kw))


def test_v13_sequence_and_side_identity(profile, monkeypatch, tmp_path):
    monkeypatch.setenv("REBOT_ASSETS_ROOT", str(tmp_path))
    robot = profile.primary_robot()
    sd = SimpleNamespace(_pair_stage="tare",_verified_pair=False,_pair_epoch=0,
                         _calibration_lock=threading.Lock(),request_tare=Mock(),robot_cfg=robot)
    bridge = SimpleNamespace(sensor_daemon=sd,mock_sensors=False,
                             get_safety_status=lambda:SimpleNamespace(motors_enabled=False))
    ctx = SimpleNamespace(bridge=bridge,profile=profile,persist_profile=Mock(return_value=True))
    def sample():
        f = TactileFrame(seq=time.monotonic_ns())
        if side:
            setattr(f,side+"_force_adc",150.)
            setattr(f,"cop_"+side+"_rc",(1.,.2))
            f.total_force_adc = 150.
        return f
    side = ""
    bridge.read_tactile = sample
    assert run_tactile_check(ctx)["next_step"] == "left"
    assert robot.calibration_status.tactile_stale
    side = "right"
    with pytest.raises(ValueError):
        run_tactile_check(ctx,"left")
    side = "left"
    assert run_tactile_check(ctx,side)["next_step"] == "right"
    side = "right"
    assert run_tactile_check(ctx,side)["next_step"] == "done"
    assert sd._verified_pair and not robot.calibration_status.tactile_stale
    ctx.persist_profile.assert_called_once()


@pytest.mark.parametrize("hover_ok,save_ok", [(False, True), (True, False), (True, True)])
def test_real_gravity_commit_requires_hover_and_persistence(profile, tmp_path, monkeypatch, hover_ok, save_ok):
    from rebot_calib_plugins import plugin_entry as entry
    from rebot_core import PluginResult
    from rebot_contracts import ExecutionMode
    from rebot_contracts.gravity_commissioning import GRAVITY_RUNTIME_FIELDS

    robot = profile.primary_robot()
    original = robot.mit_v15.model_copy(deep=True)
    robot.calibration_status.gravity_stale = True
    root = tmp_path / "calibrations"
    folder = root / robot.robot_id
    folder.mkdir(parents=True)
    latest = folder / "dynamics_latest.yaml"
    latest.write_text("previous")
    candidate = tmp_path / "dynamics_test.yaml"
    candidate.write_text("validated")
    monkeypatch.setattr(entry, "get_assets_root", lambda: tmp_path)
    monkeypatch.setattr(entry, "save_profile_snapshot", Mock())
    monkeypatch.setattr(entry, "_measured", Mock())
    monkeypatch.setattr(entry, "gravity_release", lambda *args: (True, ""))
    def save_validated(fit, directory):
        out = directory / candidate.name
        out.write_bytes(candidate.read_bytes())
        return out
    monkeypatch.setattr(entry, "save_deferred_dynamics_snapshot", save_validated)
    wall = SimpleNamespace(signature="workcell", check_acceptance=lambda robot: True)
    monkeypatch.setattr(entry.RightWall, "from_robot", lambda robot: wall)
    poses = [[0.,.5,.5,.2,0.,0.]] * 3

    def collect(ctx, params):
        robot.mit_v15.gravity_ff_scale[1] = .777
        return PluginResult(ok=True, summary="fit", data=dict(snapshot_path=str(candidate),
                            validation_poses=poses, wall_signature="workcell"))

    hover = Mock(return_value=PluginResult(ok=hover_ok, summary="hover"))
    monkeypatch.setattr(entry, "_collect_gravity", collect)
    monkeypatch.setattr(entry, "_run_gravity_comp_test_plugin", hover)
    config = original.model_dump(mode="json")
    runtime = dict(ok=True, gravity={k: config[k] for k in GRAVITY_RUNTIME_FIELDS},
                   gravity_stale=True, gravity_verified_digest="", kp=[50.] * 6,
                   kd_near=[2.] * 6, kd_far=[2.] * 6)
    bridge = SimpleNamespace(backend_name="real", set_gravity_scale=Mock(return_value={"ok":True}),
                             get_calibration_runtime=lambda: runtime,
                             get_safety_status=lambda: SimpleNamespace(estop_latched=False, m6_fault_latched=False))
    ctx = SimpleNamespace(profile=profile, execution_mode=ExecutionMode.REAL_AUTO, bridge=bridge,
                          persist_profile=Mock(return_value=save_ok), cancel_event=threading.Event(),
                          prepared_gravity_plan={"plan": {"validation_legs": []}},
                          gravity_fit_artifact=__import__("types").SimpleNamespace(deferred_static_result=None))
    if not save_ok:
        with pytest.raises(RuntimeError, match="未保存"):
            entry._run_auto_gravity_friction_plugin(ctx,{})
    else:
        assert entry._run_auto_gravity_friction_plugin(ctx,{}).ok is hover_ok
    hover.assert_called_once_with(ctx, {"test_poses_rad": poses, "_planned_legs": []})
    if hover_ok and save_ok:
        assert latest.read_text() == "validated"
        assert robot.calibration_status.gravity_verified_digest
        assert not robot.calibration_status.gravity_stale
    else:
        assert robot.mit_v15 == original and robot.calibration_status.gravity_stale
        assert bridge.set_gravity_scale.call_args.kwargs["gravity_stale"]
        assert latest.read_text() == "previous"


def test_no_reset_while_outer_edge_or_stopping_distance_unsafe(profile, tmp_path, monkeypatch):
    monkeypatch.setenv("REBOT_ASSETS_ROOT", str(tmp_path))
    rt = ReBotRTDaemon(profile, backend_override="mock", socket_path=tmp_path/"reset.sock",
                       enable_keyboard_evdev=False)
    rt.backend.connect()
    try:
        rt.enable_motors()
        rt.trigger_estop("right_wall:link4")
        rt.backend.q[:] = [1.227,2.067,1.567,-1.061,1.258,-.412]
        with pytest.raises(RuntimeError):
            rt.clear_estop()
        assert rt.get_safety_status().estop_latched
        rt.backend.q[:] = 0.
        rt.backend.dq[0] = 3.
        with pytest.raises(RuntimeError):
            rt.clear_estop()
        rt.backend.dq[:] = 0.
        assert not rt.clear_estop().estop_latched
    finally:
        rt.backend.disable(force=True)
        rt.stop()


def test_tiered_disable_and_v13_held_clear_and_m6_snap(profile, tmp_path, monkeypatch):
    monkeypatch.setenv("REBOT_ASSETS_ROOT", str(tmp_path))
    rt = ReBotRTDaemon(profile, backend_override="mock", socket_path=tmp_path / "tiered.sock",
                       enable_keyboard_evdev=False)
    rt.backend.connect()
    try:
        # 1. Near-zero E-Stop allows direct disable without confirmation
        rt.enable_motors()
        rt._v13_held = "L4_standard"
        rt.trigger_estop("test_estop")
        assert rt._v13_held == ""
        rt.backend.q[:] = 0.02
        st = rt.disable_motors()
        assert not st.motors_enabled and st.active_mode == ControlMode.STANDBY_ZERO

        # 2. Elevated E-Stop requires explicit viscous-brake confirmation
        rt.clear_estop()
        rt.enable_motors()
        rt.backend.q[:] = [0.0, 0.45, 0.50, 0.0, 0.0, 0.0]
        rt.trigger_estop("elevated_estop")
        with pytest.raises(RuntimeError, match="viscous_disable_confirm_required"):
            rt.disable_motors()
        assert rt.backend.enabled
        st2 = rt.disable_motors(confirm_viscous_disable=True)
        assert not st2.motors_enabled and st2.active_mode == ControlMode.STANDBY_ZERO

        # 3. M6 latch snaps _q_cmd to q_act and resets active TCP_PIVOT
        rt.clear_estop()
        rt.enable_motors()
        rt.acquire_lease("tcp_pivot_test", ControlMode.TCP_PIVOT)
        rt.backend.q[:] = [0.1, 0.3, 0.2, 0.0, 0.0, 0.0]
        rt._q_cmd[:] = [0.8, 0.3, 0.2, 0.0, 0.0, 0.0]
        rt.supervisor.latched = True
        rt.supervisor.reason = "test_track_err"
        rt._control_step(0.005)
        np.testing.assert_allclose(rt._q_cmd, [0.1, 0.3, 0.2, 0.0, 0.0, 0.0], atol=1e-6)
        np.testing.assert_allclose(rt._q_cmd, rt.backend.q, atol=1e-4)
        assert rt._mode == ControlMode.HOLD_GRAVITY
    finally:
        rt.backend.disable(force=True)
        rt.stop()


def test_cbf_qp_no_osqp_deprecation_warning():
    import warnings
    from rebot_contracts import ObstacleField, ObstacleSphere
    from rebot_rt_daemon.cbf_qp import CBFQPFilter

    filt = CBFQPFilter(enabled=True)
    obs = ObstacleField(spheres=[ObstacleSphere(id="s1", center_m=(0.25, 0.0, 0.2), radius_m=0.08)])
    J = np.zeros((6, 6))
    J[:3, :3] = np.eye(3)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", PendingDeprecationWarning)
        res = filt.filter_velocity(np.array([0.8, 0.0, 0.0, 0.0, 0.0, 0.0]), np.array([0.15, 0.0, 0.2]), J, obs)
        assert res.solver_status in ("osqp_projected", "fallback_projected", "nominal_safe")
    assert not [w for w in caught if issubclass(w.category, PendingDeprecationWarning)]


def test_rs_stationary_velocity_noise_clear_estop_and_safe_home_gravity_stale(profile, tmp_path, monkeypatch):
    """Real RS encoders emit 0.05-0.21 rad/s zero-mean jitter while physically stationary."""
    from unittest.mock import Mock
    from fastapi.testclient import TestClient
    from rebot_contracts.workspace import gravity_digest
    from rebot_gateway import ReBotGatewayContext, create_gateway_app
    from rebot_rt_daemon.backends import RealB601RSBackend
    from rebot_rt_daemon.backends.base import BackendFeedback

    monkeypatch.setenv("REBOT_ASSETS_ROOT", str(tmp_path))
    ctx = ReBotGatewayContext(
        get_hub_root() / "configs/profiles/b601_rs_workstation.yaml",
        backend="mock",
        socket_path=tmp_path / "gw.sock",
        recordings_dir=tmp_path / "rec",
        datasets_root=tmp_path / "ds",
        rl_checkpoints_root=tmp_path / "rl",
        generated_plugins_dir=tmp_path / "gen",
    )
    backend = Mock(spec=RealB601RSBackend)
    q_fixed = np.array([0.0, 0.48, 0.58, 0.05, -0.10, 0.0], dtype=np.float64)
    dq_cur = np.zeros(6, dtype=np.float64)
    can_ok = [True]
    backend.enabled = True
    backend.bus_connected = True
    backend.can_feedback_fresh = True
    backend.feedback_ids = tuple(range(1, 8))
    backend.can_ifindex = 42
    backend.last_reply_mono = None
    backend.last_reply_time = None
    backend.send_mit = Mock(return_value=True)
    backend.clear_faults = Mock()
    def read_feedback():
        backend.feedback_sample_time = time.monotonic()
        return BackendFeedback(
            q_act=q_fixed.copy(), dq_act=dq_cur.copy(), tau_act=np.zeros(6),
            t_mos_c=np.full(7, 30.0), gripper_deg=180.0, gripper_vel_rad_s=0.0,
            gripper_torque_nm=0.0, can_ok=can_ok[0],
        )
    backend.read_feedback = read_feedback
    rt = ReBotRTDaemon(
        ctx.profile,
        backend_override="mock",
        backend_instance=backend,
        socket_path=tmp_path / "rt_noise.sock",
        enable_keyboard_evdev=False,
    )
    rt.robot_cfg.calibration_status.gravity_stale = True
    rt.robot_cfg.calibration_status.gravity_verified_digest = ""
    ctx.bridge.backend_name = "real"
    ctx.bridge._rpc_client = __import__("types").SimpleNamespace(call=rt._handle_rpc)
    client = TestClient(create_gateway_app(ctx), base_url="http://127.0.0.1:8080", client=("127.0.0.1", 32000))
    try:
        # 1. Stationary RS noise across 25 ticks (real >=0.05s window matching 200 Hz control loop)
        import time as _time
        rng = np.random.default_rng(7)
        for _ in range(25):
            dq_cur[:] = rng.uniform(-0.18, 0.18, size=6)
            rt._control_step(0.005)
            _time.sleep(0.004)
        rt.trigger_estop("test_noise_estop")
        with pytest.raises(RuntimeError, match="200 ms"):
            rt.clear_estop()
        for _ in range(60):
            dq_cur[:] = rng.uniform(-0.18, 0.18, size=6)
            rt._control_step(0.005)
            _time.sleep(0.004)
        assert not rt.clear_estop().estop_latched

        # 2. Genuine high speed still rejected -> HTTP 409 (not 500) and does NOT clear teleop E-Stop lock
        rt.trigger_estop("test_motion_estop")
        ctx.teleop_devices.on_estop()
        clear_spy = Mock(wraps=ctx.teleop_devices.clear_estop_lock)
        monkeypatch.setattr(ctx.teleop_devices, "clear_estop_lock", clear_spy)
        dq_cur[:] = np.array([1.5, 0.0, 0.0, 0.0, 0.0, 0.0])
        r_fail = client.post("/api/robot/clear_estop")
        assert r_fail.status_code == 409
        assert rt.get_safety_status().estop_latched
        clear_spy.assert_not_called()

        # Clear once calm again
        dq_cur[:] = np.array([0.05, -0.06, 0.04, -0.05, 0.02, -0.03])
        for _ in range(60):
            rt._control_step(0.005)
            _time.sleep(0.004)
        r_ok = client.post("/api/robot/clear_estop")
        assert r_ok.status_code == 200 and not r_ok.json()["safety"]["estop_latched"]
        clear_spy.assert_called_once()

        # 3. safe_home works under gravity_stale=True when CAN is healthy (no E-Stop latch, capped <=0.30)
        can_ok[0] = True
        r_home = client.post("/api/robot/safe_home")
        assert r_home.status_code == 200
        assert not r_home.json()["safety"]["estop_latched"]
        assert r_home.json()["safety"]["active_mode"] == int(ControlMode.SAFE_HOMING)

        # 4. safe_home with bad CAN raises 409 (never 200 ok=True)
        can_ok[0] = False
        r_bad = client.post("/api/robot/safe_home")
        assert r_bad.status_code == 409
        can_ok[0] = True

        # 5. Split-process gravity_verified_digest RPC sync works and still rejects mismatches
        scale = [0.0, 0.72, 0.85, 0.82, 0.0, 0.0]
        with pytest.raises(RuntimeError, match="摘要校验"):
            rt.set_gravity_scale(scale, gravity_stale=False, gravity_verified_digest="deadbeef")
        cand = rt.robot_cfg.mit_v15.model_copy(deep=True)
        cand.gravity_ff_scale = list(scale)
        good_digest = gravity_digest(rt.right_wall.signature, cand)
        upd = rt.set_gravity_scale(scale, gravity_stale=False, gravity_verified_digest=good_digest)
        assert upd["ok"] is True and upd["gravity_stale"] is False
        assert rt.robot_cfg.calibration_status.gravity_verified_digest == good_digest
    finally:
        rt.stop()
