"""No hardware. The operator tests use real-mode policy with an in-memory command sink."""
import math
import time
from types import SimpleNamespace as NS
from unittest.mock import Mock

import numpy as np
import pytest

from rebot_contracts import get_hub_root, load_profile, ControlMode, JointState, SafetyStatus, TactileFrame, LeaseInfo
from rebot_contracts.workspace import graph_scope, motion_scope, MotionSafetyScope as Scope, task_scope, RIGHT_LIMIT
from rebot_core import BeliefStore
from rebot_rt_daemon.daemon import ReBotRTDaemon
from rebot_rt_daemon.tactile_guard import TactileGraspGuard
from rebot_sensor_daemon.cameras.orbbec_gemini2 import Gemini2CameraDriver
from rebot_teleop_plugins.twin_teleop_v15 import DigitalTwinTeleopV15Service
from rebot_teleop_plugins.palm_follow_v14 import PalmFollowV14Service, _load_v14_cfg_for_profile


@pytest.fixture
def profile():
    return load_profile(get_hub_root()/"configs/profiles/b601_rs_workstation.yaml")


def test_scoped_graph_inherits_protection_and_restores_normal(profile):
    assert RIGHT_LIMIT == .34 and profile.primary_robot().safety_shield.workspace_min_m[1] == -.38
    assert graph_scope(["calibration.auto_handeye"]) == Scope.NORMAL
    assert motion_scope("auto_gravity_sysid_probe") == Scope.CALIBRATION
    assert motion_scope("gravity_comp_interactive") == Scope.CALIBRATION
    assert motion_scope("dynamic_sdp_sysid") == Scope.CALIBRATION
    for holder in ("grasp_pick_abort","grasp_place_return","vision_grasp_pose"):
        assert motion_scope(holder, Scope.NORMAL) == Scope.GRASP
    token = task_scope.set(graph_scope(["calibration.auto_handeye","grasp.execute_pick"]))
    try:
        assert motion_scope("auto_handeye_calib") == Scope.GRASP
        assert motion_scope("return") == Scope.GRASP
    finally:
        task_scope.reset(token)
    for holder in ("palm_follow_v14_home","palm_follow_v14","auto_handeye_calib","digital_twin_v15"):
        assert motion_scope(holder) == Scope.NORMAL


def test_rt_ordinary_motion_exempt_and_protected_start_refused(profile,tmp_path,monkeypatch):
    monkeypatch.setenv("REBOT_ASSETS_ROOT", str(tmp_path))
    rt = ReBotRTDaemon(profile,backend_override="mock",socket_path=tmp_path/"task.sock",enable_keyboard_evdev=False)
    rt.backend.connect()
    try:
        rt.enable_motors()
        rt.backend.q[:] = [1.227,2.067,1.567,-1.061,1.258,-.412]
        fb = rt.backend.read_feedback()
        assert min(rt.right_wall.clearances(fb.q_act)) < 0
        assert not rt._observe_wall(fb,fb.q_act,fb.dq_act,.005)
        lease_cal = rt.acquire_lease("gravity_comp_test", ControlMode.TRAJ_TRACK)
        assert rt._guarded
        rt.release_lease(lease_cal.lease_id)
        grasp = rt.acquire_lease("grasp_pick",ControlMode.TRAJ_TRACK)
        assert not rt._guarded
        rt.release_lease(grasp.lease_id)
        for name in ("auto_handeye_calib","palm_follow_v14_home","digital_twin_v15"):
            lease = rt.acquire_lease(name,ControlMode.TRAJ_TRACK)
            assert rt.get_safety_status().motion_safety_scope == "normal"
            rt.release_lease(lease.lease_id)
    finally:
        rt.backend.disable(force=True)
        rt.stop()


@pytest.fixture
def twin(profile):
    robot = profile.primary_robot()
    q = list(robot.home_joints_rad)
    sf = SafetyStatus(can_feedback_fresh=True,motors_enabled=True)
    def acquire(*args,**kwargs):
        sf.active_lease=LeaseInfo(lease_id="twin")
        sf.active_mode=ControlMode.TELEOP_STREAM
        return sf.active_lease
    bridge = NS(backend_name="real", robot_id=robot.robot_id,
                read_joint_state=lambda: JointState(q_act_rad=q,motors_enabled=True,gripper_deg=200.),
                get_safety_status=lambda: sf,
                acquire_motion_lease=Mock(side_effect=acquire),
                release_motion_lease=Mock(),send_rt_command=Mock(),read_tactile=lambda: None)
    s = DigitalTwinTeleopV15Service(bridge,BeliefStore(),profile)
    s._active = True
    s._mode = "JOINT"
    return s


def action(s, kind, **params):
    data = dict(action=kind, token=s.operator.token,seq=s.operator.seq+1,
                sent_ms=int(time.time()*1000),live=False,payload={})
    return s.operator_action(**(data | params))


def test_hold_preview_and_release(twin):
    s = twin
    assert not s.set_armed(True)["ok"]
    assert not s.reset_home()["ok"]
    assert not s.toggle_tcp_pivot_pause(True)["ok"]
    original_gripper = s._gripper_des_deg
    assert s.stop_tcp_pivot()["ok"]
    assert s._gripper_des_deg == original_gripper
    assert action(s,"sync")["session"]
    assert not action(s,"sync",token="")["ok"]
    q = s._q_des_rad.copy()
    q[0] += .2
    assert action(s,"preview",payload={"q_des_rad":q.tolist()})["ok"]
    assert s.status_dict()["preview_valid"] and len(s.operator.path)>2
    s.bridge.send_rt_command.assert_not_called()
    assert action(s,"start")["ok"]
    assert action(s,"pulse")["ok"]
    for i in range(2):
        s.operator.tick(s.bridge.read_joint_state())
    cmd = s.bridge.send_rt_command.call_args.args[0]
    assert cmd.armed and abs(cmd.q_des_rad[0]-q[0]) > .18
    assert action(s,"release")["ok"]
    assert not s._armed and s._lease_id is None
    assert not action(s,"pulse")["ok"]
    assert not action(s,"start")["ok"]
    assert action(s,"home")["ok"] and not s._armed
    assert s.bridge.send_rt_command.call_count == 2


def test_live_timeout_and_feedback(twin):
    s = twin
    assert action(s,"sync")["ok"]
    assert action(s,"start",live=True)["ok"]
    assert action(s,"pulse")["ok"]
    assert not action(s,"pulse",token="f"*48)["ok"] and s._armed
    assert not action(s,"pulse",seq=s.operator.pulse_seq)["ok"] and not s._armed
    assert action(s,"sync")["ok"]
    assert action(s,"start",live=True)["ok"]
    s.operator.deadline = time.monotonic()-1.
    assert not action(s,"pulse")["ok"] and not s._armed
    assert not action(s,"sync",sent_ms=1)["ok"]
    s.bridge.read_joint_state=lambda:None
    assert not action(s,"sync")["ok"]
    s.bridge.read_joint_state=lambda:JointState(monotonic_ns=1)
    assert not action(s,"sync")["ok"]
    s.bridge.send_rt_command.assert_not_called()


def test_v15_rejects_ik_limits_and_v13_blind_close(twin):
    s=twin
    assert action(s,"sync")["ok"]
    for invalid in ({"q_des_rad":[8.]*6},{"mode":"IK_3D","ik_target_xyz":[1.,1.,1.]},
                    {"udp_bridge":True},{"q_des_rad":[math.nan]*6}):
        assert not action(s,"preview",payload=invalid)["ok"]
        assert not s.operator.checked
        assert action(s,"sync")["ok"]
    assert action(s,"preview",payload={"mode":"JOINT","gripper_deg":100.})["ok"]
    assert action(s,"start")["ok"]
    s.operator.last_tick -= .02
    with pytest.raises(ValueError,match="触觉"):
        s.operator.tick(s.bridge.read_joint_state())
    s.bridge.send_rt_command.assert_not_called()


def test_v13_sensor_restart_and_one_sided_pressure():
    g=TactileGraspGuard()
    g.v13_enabled=g.require_verified=True
    for seq in (25,1,2):
        f=TactileFrame(seq=seq,v13_verified=True,left_force_adc=160.,right_force_adc=0.,total_force_adc=160.)
        assert g.step(f,150.).gripper_deg_cmd == 150.
    assert g.step(TactileFrame(seq=3,v13_verified=True),150.).gripper_deg_cmd < 150.


@pytest.mark.parametrize("fail_fast",[False,True])
def test_camera_mode_restored(profile,fail_fast):
    cfg=profile.cameras[0]
    driver=Gemini2CameraDriver(cfg)
    driver._hw_info={"serial":cfg.serial}
    old,new=NS(name="Dense"),NS(name="Binned Sparse Default")
    dev=NS(current=old)
    modes=NS(get_count=lambda:2,get_depth_work_mode_by_index=lambda i:[old,new][i])
    dev.get_depth_work_mode_list=lambda:modes
    dev.get_depth_work_mode=lambda:dev.current
    dev.set_depth_work_mode=lambda m:setattr(dev,"current",m)
    driver._pipeline=NS(get_device=lambda:dev,stop=Mock())
    def reopen():
        if fail_fast and driver.palm_fast:
            raise RuntimeError("unsupported")
        driver._pipeline=NS(get_device=lambda:dev,stop=Mock())
    driver.open=reopen
    driver.set_palm_mode(True)
    assert driver.palm_fast is not fail_fast
    assert dev.current is (old if fail_fast else new)
    assert bool(driver.fallback_reason) == fail_fast
    driver.set_palm_mode(False)
    assert dev.current is old and not driver.palm_fast


def test_original_palm_limits(profile):
    cfg=_load_v14_cfg_for_profile(profile)
    assert cfg.safety.workspace_min[1] == pytest.approx(profile.primary_robot().safety_shield.workspace_min_m[1])
    assert max(cfg.safety.max_vel_joints) == 2.5
    assert [2.5*v for v in PalmFollowV14Service.SPEEDS.values()] == [.625,1.25,1.875,2.5]


def test_local_operator_http_to_mock_rt(tmp_path,monkeypatch):
    import uuid
    from fastapi.testclient import TestClient
    from rebot_gateway import ReBotGatewayContext, create_gateway_app
    from rebot_contracts import get_assets_root
    # Isolate compiled assets, recordings and IPC from any running workstation.
    (tmp_path/"robot_assets").mkdir()
    for name in ("urdf", "mjcf"):
        (tmp_path/"robot_assets"/name).symlink_to(get_assets_root()/"robot_assets"/name)
    monkeypatch.setenv("REBOT_ASSETS_ROOT",str(tmp_path))
    ctx=ReBotGatewayContext(get_hub_root()/"configs/profiles/b601_rs_workstation.yaml",
          backend="mock",mock_sensors=True,embedded=True,enable_evdev=False,recordings_dir=tmp_path/"mcap",
          shm_prefix="op"+uuid.uuid4().hex[:7],socket_path=tmp_path/"hold.sock")
    # Exercise HTTP, the twin worker, shared memory and RT. Do not start unrelated
    # voice/discovery/world-watcher threads (cold detector imports can stall Python).
    ctx.bridge.start()
    try:
        url=f"http://127.0.0.1:{ctx.port}"
        app=create_gateway_app(ctx)
        client=TestClient(app,base_url=url,client=("127.0.0.1",1234),headers={"Origin":url})
        assert client.post("/api/palm_follow/speed",json={"level":"low"}).json()["palm_follow"]["speed_cap_rad_s"]==.625
        assert client.post("/api/palm_follow/speed",json={"level":"turbo"}).status_code==422
        base="/api/twin/teleop/"
        assert client.post(base+"open",json={}).json()["ok"]
        assert ctx.bridge.backend_name=="mock"
        ctx.bridge.enable_motors()
        deadline = time.monotonic()+2
        while time.monotonic()<deadline:
            st = ctx.bridge.read_joint_state()
            if st and st.motors_enabled:
                break
            time.sleep(.01)
        assert st and st.motors_enabled
        seq=0
        token=""
        def post(op,**payload):
            nonlocal seq
            seq+=1
            return client.post(base+"operator",json={"action":op,"token":token,"seq":seq,
                               "sent_ms":int(time.time()*1000),"payload":payload}).json()
        data={"action":"sync","seq":1,"sent_ms":int(time.time()*1000)}
        assert client.post(base+"operator",json=data,headers={"Origin":"https://other.invalid"}).status_code==403
        result=post("sync")
        assert result["ok"],result
        token=result["session"]
        initial=ctx.bridge.read_joint_state().q_act_rad
        q=initial.copy()
        q[0]+=.2
        preview=post("preview",q_des_rad=q)
        assert preview["ok"] and preview["twin_teleop"]["preview_valid"],preview
        assert abs(ctx.bridge.read_joint_state().q_act_rad[0]-initial[0])<.01
        assert post("start")["ok"]
        for _ in range(6):
            time.sleep(.04)
            pulse = post("pulse")
            assert pulse["ok"], (pulse, ctx.twin_v15.status_dict()["arm_reason"],ctx.twin_v15.status_dict()["last_error"])
        assert abs(ctx.bridge.read_joint_state().q_act_rad[0]-initial[0])>.01
        assert post("release")["ok"]
        assert ctx.bridge.get_safety_status().active_mode == ControlMode.HOLD_GRAVITY
        assert post("home")["ok"] and not ctx.twin_v15.status_dict()["armed"]
        assert post("start")["ok"]
        time.sleep(ctx.twin_v15.operator.TIMEOUT + 0.08)
        assert not ctx.twin_v15.status_dict()["armed"]
        assert ctx.bridge.get_safety_status().active_mode == ControlMode.HOLD_GRAVITY
        assert not post("pulse")["ok"]
    finally:
        ctx.stop()


def test_independent_camera_window():
    from rebot_sensor_daemon.daemon import CaptureWindow
    window = CaptureWindow()
    for i in range(3600):
        window.add(i / 60, i % 2 == 0)
    assert not window.stats(59.99)
    window.add(60., True)
    assert window.stats(60.) == {"color_60s_fps": 60, "depth_60s_fps": 30, "capture_60s_passed": False}
    for i in range(3601, 7201):
        window.add(i / 60, True)
    assert window.stats(120.) == {"color_60s_fps": 60, "depth_60s_fps": 60, "capture_60s_passed": True}


def test_v15_gravity_gate_independent_from_wall(twin):
    sf = twin.bridge.get_safety_status()
    sf.right_wall_verified = False
    sf.gravity_stale = True
    assert action(twin,"sync")["ok"]
    assert action(twin,"preview")["ok"]
    assert not action(twin,"start")["ok"]
    twin.bridge.send_rt_command.assert_not_called()
    sf.gravity_stale = False
    assert action(twin,"sync")["ok"]
    assert action(twin,"start",live=True)["ok"]
    sf.can_feedback_fresh = False
    with pytest.raises(ValueError,match="CAN"):
        twin.operator.tick(twin.bridge.read_joint_state())
    twin.bridge.send_rt_command.assert_not_called()


def test_v15_rt_command_timeout_and_write_failure(profile, tmp_path, monkeypatch):
    monkeypatch.setenv("REBOT_LOG_ROOT",str(tmp_path))
    rt = ReBotRTDaemon(profile,backend_override="mock",enable_keyboard_evdev=False)
    rt.backend.connect()
    try:
        rt.enable_motors()
        rt.acquire_lease("digital_twin_v15",ControlMode.TELEOP_STREAM)
        rt._q_cmd[0] += .05
        rt._last_cmd_rx_mono = time.monotonic() - .3
        q = rt.backend.read_feedback().q_act.copy()
        rt._control_step(.005)
        assert rt._watchdog_tripped and rt._mode == ControlMode.HOLD_GRAVITY
        np.testing.assert_allclose(rt._q_cmd, q, atol=.001)
        rt.acquire_lease("digital_twin_v15", ControlMode.TELEOP_STREAM)
        monkeypatch.setattr(rt.backend,"send_mit",lambda *a,**k:False)
        rt._control_step(.005)
        assert rt._estop_latched and rt._mode == ControlMode.ESTOP_LATCHED
        assert not rt._lease.lease_id and rt._estop_source == "v15:can_write_failed"
    finally:
        rt.backend.disable(force=True)
        rt.stop()


def test_palm_physical_extrinsic_matches_current_wrist(profile,monkeypatch):
    from rebot_contracts import camera_binding
    from rebot_teleop_plugins.palm_follow_v14 import _physical_wrist_transform
    from rebot_rt_daemon.mit_v15_core import PinocchioDynamicsModel
    r = profile.primary_robot()
    backend = NS(tcp_frame="link6",_dyn=PinocchioDynamicsModel(
        r.assets.urdf,tcp_frame="link6",joint_offset_rad=r.joint_offset_rad))
    monkeypatch.setattr(camera_binding,"bound_handeye",lambda *_:None)
    with pytest.raises(ValueError):
        _physical_wrist_transform(profile,"wrist_rgbd",backend)
    monkeypatch.setattr(camera_binding,"bound_handeye",lambda *_:{"t_cam2tcp_4x4":np.eye(4)})
    with pytest.raises(ValueError):
        _physical_wrist_transform(profile,"front_rgb",backend)
    T = _physical_wrist_transform(profile,"wrist_rgbd",backend)
    assert T.shape == (4,4) and np.isfinite(T).all()
    assert np.linalg.norm(T[:3,3]) > 0


def test_v15_preview_rollback_and_velocity_vector_and_gemini2_recovery(profile, twin):
    s = twin
    assert action(s, "sync")["ok"]
    q_before = s._q_des_rad.copy()
    bad_q = q_before.copy()
    bad_q[0] = 9.0
    assert not action(s, "preview", payload={"q_des_rad": bad_q.tolist()})["ok"]
    np.testing.assert_allclose(s._q_des_rad, q_before)

    # Non-no-op clip in direct update_command
    s.update_command(q_des_rad=[9.0] * 6)
    assert float(np.max(np.abs(s._q_des_rad))) < 8.0

    # 6-vector velocity reversal produces smooth braking without sign flip jump
    assert action(s, "sync")["ok"]
    assert action(s, "start", live=True)["ok"]
    s.operator.tick(s.bridge.read_joint_state())  # Tick 1 arms with active lease
    s.operator.vel[:] = 0.4
    s.operator.sent = q_before.copy()
    s.operator.grip = float(s._gripper_des_deg)
    s._q_des_rad = q_before.copy()
    s._q_des_rad[0] -= 0.2
    s.operator.last_tick = time.monotonic() - 0.02
    s.operator.deadline = time.monotonic() + 1.0
    s.operator.tick(s.bridge.read_joint_state())
    assert s.operator.vel[0] < 0.4 and s.operator.vel[0] > 0.0

    # Gemini 2 set_palm_mode clears _restoring even when restore throws
    cfg = profile.cameras[0]
    drv = Gemini2CameraDriver(cfg)
    drv._restore_mode = (NS(set_depth_work_mode=Mock(side_effect=RuntimeError("boom")), get_depth_work_mode=lambda: NS(name="Other")), NS(name="Dense"))
    drv.palm_fast = True
    with pytest.raises(RuntimeError, match="boom"):
        drv.set_palm_mode(False)
    assert drv._restoring is False and drv.palm_fast is False


def test_palm_real_start_reports_gravity_stale_and_blocks_before_home(profile, monkeypatch):
    from rebot_contracts import camera_binding

    sf = SafetyStatus(motors_enabled=True, estop_latched=False, m6_fault_latched=False, gravity_stale=True)
    bridge = NS(
        backend_name="real",
        get_safety_status=lambda: sf,
        read_camera=lambda cam_id, max_age_s=0.15: (np.zeros((10, 10, 3), np.uint8), np.ones((10, 10), np.float32), {}),
        read_joint_state=lambda: JointState(q_act_rad=[0.0] * 6),
        stream_joint_trajectory=Mock(side_effect=AssertionError("must not move arm")),
    )
    svc = PalmFollowV14Service(bridge, BeliefStore(), profile)

    # (a) Unbound camera + gravity_stale -> wrist_camera_unverified mentioning gravity_stale
    monkeypatch.setattr(camera_binding, "bound_handeye", lambda *_: None)
    r_unbound = svc.start(cam_id="wrist_rgbd", virtual_preview=False, move_to_home=True)
    assert r_unbound["ok"] is False
    assert r_unbound["error"] == "wrist_camera_unverified"
    assert "gravity_stale=True" in r_unbound["summary"]
    bridge.stream_joint_trajectory.assert_not_called()

    # (b) Bound camera + fresh depth + gravity_stale -> gravity_unverified without moving arm
    monkeypatch.setattr(camera_binding, "bound_handeye", lambda *_: {"t_cam2tcp_4x4": np.eye(4)})
    r_grav = svc.start(cam_id="wrist_rgbd", virtual_preview=False, move_to_home=True)
    assert r_grav["ok"] is False
    assert r_grav["error"] == "gravity_unverified"
    assert "gravity_stale=True" in r_grav["summary"]
    bridge.stream_joint_trajectory.assert_not_called()


def test_palm_ws_profile_and_tactile_offline_error_and_startup_noop(profile, tmp_path, monkeypatch):
    from pathlib import Path
    from rebot_contracts import v13
    from rebot_core.runtime_bridge import HubRuntimeBridge
    from rebot_sensor_daemon.tactile.sen0705_rs485 import SEN0705TactileDriver
    from rebot_teleop_plugins.palm_follow_v14 import _load_v14_cfg_for_profile

    # 1. Palm uses the ordinary workspace.
    cfg = _load_v14_cfg_for_profile(profile)
    assert cfg.safety.workspace_min[1] == profile.primary_robot().safety_shield.workspace_min_m[1]

    # 2. V13 tactile offline/re-enumerating raises transient OSError, NOT serial mismatch RuntimeError
    drv = SEN0705TactileDriver(left_port="/dev/nonexistent_tac_l", right_port="/dev/nonexistent_tac_r")
    drv.require_v13 = True
    with pytest.raises(OSError, match="离线/重枚举"):
        drv.open()

    # Wrong serials when ports DO exist still raise RuntimeError serial mismatch
    fake_l = tmp_path / "tac_l"
    fake_r = tmp_path / "tac_r"
    fake_l.write_text("")
    fake_r.write_text("")
    drv2 = SEN0705TactileDriver(left_port=str(fake_l), right_port=str(fake_r))
    drv2.require_v13 = True
    import rebot_sensor_daemon.tactile.sen0705_rs485 as tac_mod
    monkeypatch.setattr(
        tac_mod,
        "inspect_tactile_serial_ports",
        lambda: [
            {"realpath": str(fake_l.resolve()), "serial": v13.SERIALS[1]},
            {"realpath": str(fake_r.resolve()), "serial": v13.SERIALS[0]},
        ],
    )
    with pytest.raises(RuntimeError, match="序列号不匹配"):
        drv2.open()

    # 3. HubRuntimeBridge.start does NOT recompile URDF when compiled hash + files are already valid
    import rebot_urdf_studio
    boom = Mock(side_effect=AssertionError("must not recompile unchanged assembly on startup"))
    monkeypatch.setattr(rebot_urdf_studio, "build_and_sync_profile", boom)
    rb = HubRuntimeBridge(profile, BeliefStore(), backend="mock", socket_path=tmp_path / "rb.sock", enable_evdev=False)
    # Force non-rebuild branch verification using real asset paths
    assets = profile.primary_robot().assets
    assert Path(assets.urdf).is_file() and Path(assets.mjcf).is_file()
    rb.start()
    try:
        boom.assert_not_called()
    finally:
        rb.stop()


def test_visual_servo_v13_guarded_pinch_close_open_and_no_arm_estop(profile, tmp_path, monkeypatch):
    from rebot_contracts import RTCommandPacket, v13

    monkeypatch.setenv("REBOT_ASSETS_ROOT", str(tmp_path))
    rt = ReBotRTDaemon(profile, backend_override="mock", socket_path=tmp_path / "vs_grip.sock", enable_keyboard_evdev=False)
    rt.backend.connect()
    try:
        rt.enable_motors()
        rt.tactile_guard.v13_enabled = True
        rt.tactile_guard.require_verified = True
        rt._gripper_cmd_deg = 200.0
        rt.backend.gripper_deg = 200.0
        lease = rt.acquire_lease("palm_follow_v14", ControlMode.VISUAL_SERVO)
        q_hold = rt.backend.read_feedback().q_act.tolist()
        seq = 0
        box: dict[str, object] = {"tac": None, "cmd": None}
        rt.shm_tactile = NS(read=lambda: box["tac"])
        rt.shm_cmd = NS(read=lambda: box["cmd"])

        def _tick(gripper_deg: float, *, guarded: bool = True, tac: TactileFrame | None = None):
            nonlocal seq
            seq += 1
            if tac is None:
                tac = TactileFrame(
                    seq=seq,
                    sensor_ok=True,
                    v13_verified=True,
                    monotonic_ns=time.monotonic_ns(),
                )
            box["tac"] = tac
            box["cmd"] = RTCommandPacket(
                robot_id=rt.robot_id,
                lease_id=lease.lease_id,
                mode=ControlMode.VISUAL_SERVO,
                q_des_rad=q_hold,
                dq_des_rad_s=[0.0] * 6,
                gripper_deg=gripper_deg,
                max_speed_rad_s=1.0,
                tactile_guard_enabled=guarded,
                tactile_force_tier="L4_standard",
                armed=True,
            )
            rt._last_cmd_rx_mono = time.monotonic()
            rt._control_step(0.005)
            return rt._gripper_cmd_deg

        # 1. Opening succeeds with v2.0 L0 slew-rate limiting (<= 280 deg/s = 1.4 deg / 5 ms tick)
        g1 = _tick(240.0, guarded=False)
        assert g1 == pytest.approx(201.4, abs=0.1)
        assert not rt._estop_latched

        # 2. Closing with tactile_guard_enabled=False is blocked (no blind close)
        g2 = _tick(180.0, guarded=False)
        assert g2 == pytest.approx(g1)
        assert not rt._estop_latched

        # 3. Closing with tactile_guard_enabled=True + verified zero-force closes smoothly in free air
        g3 = _tick(180.0, guarded=True)
        assert g3 < g1 - 1.0 and g3 >= 180.0
        assert not rt._estop_latched

        # 4a. Overload stops closing without arm E-Stop
        spec = v13.LEVELS["L4_standard"]
        tac_over = TactileFrame(
            seq=seq + 10,
            sensor_ok=True,
            v13_verified=True,
            monotonic_ns=time.monotonic_ns(),
            left_force_adc=spec["effective"][2],
            right_force_adc=spec["effective"][2],
            total_force_adc=spec["effective"][2] * 2,
            peak_cell_adc=spec["effective"][1] + 50,
        )
        g4 = _tick(100.0, guarded=True, tac=tac_over)
        assert g4 == pytest.approx(g3)
        assert not rt._estop_latched

        # 4b. Asymmetric single-sided touch stops closing without arm E-Stop
        tac_asym = TactileFrame(
            seq=seq + 20,
            sensor_ok=True,
            v13_verified=True,
            monotonic_ns=time.monotonic_ns(),
            left_force_adc=spec["touch"] + 100.0,
            right_force_adc=0.0,
            total_force_adc=spec["touch"] + 100.0,
        )
        g5 = _tick(100.0, guarded=True, tac=tac_asym)
        assert g5 == pytest.approx(g3)
        assert not rt._estop_latched

        # 4c. Offline sensor stops closing without arm E-Stop
        tac_off = TactileFrame(seq=seq + 30, sensor_ok=False, v13_verified=False, monotonic_ns=time.monotonic_ns())
        g6 = _tick(100.0, guarded=True, tac=tac_off)
        assert g6 == pytest.approx(g3)
        assert not rt._estop_latched

        # 4d. Balanced target contact latches _v13_held without E-Stop
        half_t = 0.5 * spec["effective"][0]
        tac_hold = TactileFrame(
            seq=seq + 40,
            sensor_ok=True,
            v13_verified=True,
            monotonic_ns=time.monotonic_ns(),
            left_force_adc=half_t,
            right_force_adc=half_t,
            total_force_adc=spec["effective"][0],
            peak_cell_adc=100.0,
        )
        g7 = _tick(100.0, guarded=True, tac=tac_hold)
        assert g7 == pytest.approx(g3)
        assert rt._v13_held == "L4_standard"
        assert not rt._estop_latched

        # 5. Opening immediately clears _v13_held and opens smoothly (slew-limited) even if contact drops
        g8 = _tick(260.0, guarded=True, tac=tac_off)
        assert g8 > g7 and g8 == pytest.approx(g7 + 1.4, abs=0.1)
        assert rt._v13_held == ""
        assert not rt._estop_latched
    finally:
        rt.backend.disable(force=True)
        rt.stop()


def test_pinch_mapper_normalized_ratio_and_motion_threshold():
    from rebot_teleop_plugins.palm_follow_v14 import PinchGripperMapper
    from rebot_teleop_plugins.v14_core import pinch_ratio_and_px

    mapper = PinchGripperMapper(closed_deg=0.0, open_deg=280.0)
    assert mapper.move_speed_threshold == pytest.approx(1.20)

    # Distance-invariant ratio: 0.22 -> closed, 1.00 -> open (slew-limited to <= 360 deg/s to avoid CAN J7 jump)
    mapper.seed(140.0)
    g_step1 = mapper.update(None, 1.0, 0.25, pinch_ratio=0.22)
    assert g_step1 is not None and 134.0 <= g_step1 < 140.0
    assert mapper.frozen_by_motion is False
    g_open = None
    for k in range(1, 20):
        val = mapper.update(None, 1.0 + k * 0.05, 0.25, pinch_ratio=1.00)
        if val is not None:
            g_open = val
    assert g_open is not None and g_open > 240.0
    mapper.seed(140.0)
    g_open_step1 = mapper.update(None, 2.0, 0.25, pinch_ratio=1.00)
    assert g_open_step1 is not None and 140.0 < g_open_step1 <= 146.0

    # The configured boundary is inclusive; the next higher sample freezes.
    assert mapper.update(None, 2.05, 1.20, pinch_ratio=1.00) is not None
    assert mapper.update(None, 2.1, 1.21, pinch_ratio=0.22) is None
    assert mapper.frozen_by_motion is True

    # Pixel fallback remains functional and slew-limited
    mapper.seed(140.0)
    g_px1 = mapper.update(20.0, 2.2, 0.0)
    assert g_px1 is not None and 134.0 <= g_px1 < 140.0

    # pinch_ratio_and_px computes normalized ratio independent of scale
    def _make_lm(scale: float):
        lms = [NS(x=0.5, y=0.5) for _ in range(21)]
        lms[0] = NS(x=0.5, y=0.5)
        lms[9] = NS(x=0.5, y=0.5 - scale)
        lms[4] = NS(x=0.5, y=0.5)
        lms[8] = NS(x=0.5 + 0.5 * scale, y=0.5)
        return lms

    r_near, px_near, _, _ = pinch_ratio_and_px(_make_lm(0.20), (480, 640, 3))
    r_far, px_far, _, _ = pinch_ratio_and_px(_make_lm(0.10), (480, 640, 3))
    assert px_near == pytest.approx(px_far * 2.0, abs=2.0)
    assert r_near == pytest.approx(r_far, abs=0.05)


def test_lk_palm_bridge_lazy_gray_and_bridge_fallback():
    from rebot_teleop_plugins.v14_core import LKPalmBridge

    bridge = LKPalmBridge(enable=True, max_frames=5, box_half=20, max_step_px=50.0)
    img = np.zeros((120, 160, 3), dtype=np.uint8)
    for y in range(20, 100, 10):
        for x in range(20, 140, 10):
            img[y : y + 4, x : x + 4] = 220

    # Detection frame skips eager grayscale conversion
    u, v, src = bridge.update_rgb(img, (80.0, 60.0))
    assert src == "det" and u == 80.0 and v == 60.0
    assert bridge._prev_gray is None

    # Drop detection -> lazily converts previous frame and bridges via LK
    u2, v2, src2 = bridge.update_rgb(img, None)
    assert src2 == "lk"
    assert abs(u2 - 80.0) < 1.5 and abs(v2 - 60.0) < 1.5


def test_camera_palm_exposure_set_and_restore(profile, monkeypatch):
    import sys
    import types

    fake_prop = NS(
        OB_PROP_COLOR_AUTO_EXPOSURE_PRIORITY_INT=1,
        OB_PROP_COLOR_AUTO_EXPOSURE_BOOL=2,
        OB_PROP_COLOR_AE_MAX_EXPOSURE_INT=3,
    )
    fake_perm = NS(PERMISSION_READ_WRITE=3)
    fake_mod = types.ModuleType("pyorbbecsdk")
    fake_mod.OBPropertyID = fake_prop
    fake_mod.OBPermissionType = fake_perm
    monkeypatch.setitem(sys.modules, "pyorbbecsdk", fake_mod)

    cfg = profile.cameras[0]
    drv = Gemini2CameraDriver(cfg)
    drv._hw_info = {"serial": cfg.serial}
    old_m, new_m = NS(name="Dense"), NS(name="Binned Sparse Default")
    props = {1: 1, 2: False, 3: 33000}
    dev = NS(
        current=old_m,
        get_depth_work_mode_list=lambda: NS(get_count=lambda: 2, get_depth_work_mode_by_index=lambda i: [old_m, new_m][i]),
        get_depth_work_mode=lambda: dev.current,
        set_depth_work_mode=lambda m: setattr(dev, "current", m),
        is_property_supported=lambda pid, perm=None: True,
        get_int_property=lambda pid: props[pid],
        set_int_property=lambda pid, val: props.__setitem__(pid, int(val)),
        get_bool_property=lambda pid: props[pid],
        set_bool_property=lambda pid, val: props.__setitem__(pid, bool(val)),
        get_int_property_range=lambda pid: NS(min=100, max=33000),
    )
    drv._pipeline = NS(get_device=lambda: dev, stop=Mock())
    drv.open = lambda: setattr(drv, "_pipeline", NS(get_device=lambda: dev, stop=Mock()))

    drv.set_palm_mode(True)
    assert props[1] == 0 and props[2] is True and props[3] == 12000

    drv.set_palm_mode(False)
    assert props[1] == 1 and props[2] is False and props[3] == 33000


def test_safe_home_v13_tactile_guarded_close_and_contact_stop(profile, tmp_path, monkeypatch):
    from rebot_contracts import v13

    monkeypatch.setenv("REBOT_ASSETS_ROOT", str(tmp_path))
    rt = ReBotRTDaemon(profile, backend_override="mock", socket_path=tmp_path / "sh_v13.sock", enable_keyboard_evdev=False)
    rt.backend.connect()
    try:
        # 1. Free-air verified SEN0705: Safe-Home targets closed_deg and closes smoothly with reduced kd7
        rt.enable_motors()
        rt.tactile_guard.v13_enabled = True
        rt.tactile_guard.require_verified = True
        rt.backend.q[:] = 0.0
        rt.backend.gripper_deg = 220.0
        rt._gripper_cmd_deg = 220.0
        box: dict[str, object] = {"tac": None}
        rt.shm_tactile = NS(read=lambda: box["tac"])
        captured_mits = []
        orig_send = rt.backend.send_mit

        def _spy_send(q, dq, kp, kd, tau, g_deg, gripper_mit=None):
            captured_mits.append((g_deg, gripper_mit))
            return orig_send(q, dq, kp, kd, tau, g_deg, gripper_mit=gripper_mit)

        monkeypatch.setattr(rt.backend, "send_mit", _spy_send)
        rt.request_safe_home(disable_on_done=False)
        expected_closed = float(rt.robot_cfg.end_effector.closed_deg)
        assert rt._home_target_gripper_deg == pytest.approx(expected_closed)
        assert rt._home_gripper_blocked is False

        seq = 0
        for _ in range(40):
            seq += 1
            box["tac"] = TactileFrame(seq=seq, sensor_ok=True, v13_verified=True, monotonic_ns=time.monotonic_ns())
            rt._home_start_t -= 0.1
            rt._control_step(0.005)
        assert not rt._estop_latched
        assert rt._gripper_cmd_deg < 210.0
        mit_entries = [m for _, m in captured_mits if m is not None]
        # v2.0 safety: J7 damping MUST remain >= 1.8 (never dropped to 0.35 underdamped)
        assert mit_entries and all(m[3] >= 1.8 and m[1] == 0.0 for m in mit_entries)

        # 2. Contact during Safe-Home halts closing safely without E-Stop and arm still finishes homing
        rt.backend.gripper_deg = 180.0
        rt._gripper_cmd_deg = 180.0
        rt.request_safe_home(disable_on_done=False)
        spec = v13.LEVELS["L4_standard"]
        seq += 1
        box["tac"] = TactileFrame(
            seq=seq,
            sensor_ok=True,
            v13_verified=True,
            monotonic_ns=time.monotonic_ns(),
            left_force_adc=spec["effective"][0] * 0.5,
            right_force_adc=spec["effective"][0] * 0.5,
            total_force_adc=spec["effective"][0],
            peak_cell_adc=100.0,
        )
        rt._home_start_t -= 0.5
        rt._control_step(0.005)
        assert rt._home_gripper_blocked is True
        assert not rt._estop_latched
        assert rt._gripper_cmd_deg == pytest.approx(180.0)
        # Complete the arm segment and confirm a stable hold. Expiry alone
        # cannot establish arrival (see test_homing_timeout_never_counts_as_arrival_or_disables).
        rt._home_start_t = time.monotonic() - rt._home_duration_s
        rt._home_seg_start_t = rt._home_start_t
        rt._control_step(0.005)
        assert rt._home_settle_since > 0.0
        rt._home_settle_since -= .26
        rt._control_step(0.005)
        assert rt._mode == ControlMode.HOLD_GRAVITY
        assert rt.get_safety_status().home_status == "arm_arrived"
        assert rt._gripper_cmd_deg == pytest.approx(180.0)
        assert not rt._estop_latched

        # 3. Offline tactile sensor during Safe-Home blocks closing without E-Stop
        rt.backend.gripper_deg = 160.0
        rt._gripper_cmd_deg = 160.0
        rt.request_safe_home(disable_on_done=False)
        box["tac"] = None
        rt._home_start_t -= 0.5
        rt._control_step(0.005)
        assert rt._home_gripper_blocked is True
        assert rt._gripper_cmd_deg == pytest.approx(160.0)
        assert not rt._estop_latched
    finally:
        rt.backend.disable(force=True)
        rt.stop()


def test_visual_servo_v13_free_air_fast_close_damping_and_touch_revert(profile, tmp_path, monkeypatch):
    from rebot_contracts import RTCommandPacket, v13

    monkeypatch.setenv("REBOT_ASSETS_ROOT", str(tmp_path))
    rt = ReBotRTDaemon(profile, backend_override="mock", socket_path=tmp_path / "vs_fast.sock", enable_keyboard_evdev=False)
    rt.backend.connect()
    try:
        rt.enable_motors()
        rt.tactile_guard.v13_enabled = True
        rt.tactile_guard.require_verified = True
        rt._gripper_cmd_deg = 220.0
        rt.backend.gripper_deg = 220.0
        lease = rt.acquire_lease("palm_follow_v14", ControlMode.VISUAL_SERVO)
        q_hold = rt.backend.read_feedback().q_act.tolist()
        box: dict[str, object] = {"tac": None, "cmd": None}
        rt.shm_tactile = NS(read=lambda: box["tac"])
        rt.shm_cmd = NS(read=lambda: box["cmd"])
        last_mit: list[tuple[float, float, float, float, float] | None] = [None]
        orig_send = rt.backend.send_mit

        def _spy(q, dq, kp, kd, tau, g_deg, gripper_mit=None):
            last_mit[0] = gripper_mit
            return orig_send(q, dq, kp, kd, tau, g_deg, gripper_mit=gripper_mit)

        monkeypatch.setattr(rt.backend, "send_mit", _spy)
        spec = v13.LEVELS["L4_standard"]
        m7 = rt.robot_cfg.motors[6]

        # Free-air closing: L0 slew-limited step (-2.1 deg / 5 ms tick), reduced kd7 == 0.35, torque cap intact, dq=0
        box["tac"] = TactileFrame(seq=1, sensor_ok=True, v13_verified=True, monotonic_ns=time.monotonic_ns())
        box["cmd"] = RTCommandPacket(
            robot_id=rt.robot_id,
            lease_id=lease.lease_id,
            mode=ControlMode.VISUAL_SERVO,
            q_des_rad=q_hold,
            dq_des_rad_s=[0.0] * 6,
            gripper_deg=100.0,
            max_speed_rad_s=1.0,
            tactile_guard_enabled=True,
            tactile_force_tier="L4_standard",
            armed=True,
        )
        rt._last_cmd_rx_mono = time.monotonic()
        rt._control_step(0.005)
        assert rt._gripper_cmd_deg == pytest.approx(218.6, abs=0.1)
        assert last_mit[0] is not None
        g_pos, g_vel, g_kp, g_kd, g_tau = last_mit[0]
        assert g_vel == pytest.approx(math.radians(-280.0))
        assert g_kd >= 1.8
        assert g_kp * abs(g_pos - math.radians(rt.backend.gripper_deg)) <= spec["torque"] + 1e-3

        # Even in free air, stalled feedback cannot accumulate a wind-up beyond the torque envelope.
        fb_fixed = 220.0
        max_delta_deg = math.degrees(spec["torque"] / max(m7.kp * spec["kp"], 0.001))
        for step_seq in range(2, 20):
            rt.backend.gripper_deg = fb_fixed
            box["tac"] = TactileFrame(seq=step_seq, sensor_ok=True, v13_verified=True, monotonic_ns=time.monotonic_ns())
            rt._last_cmd_rx_mono = time.monotonic()
            rt._control_step(0.005)
            expected_g = max(fb_fixed - max_delta_deg, fb_fixed - 1.4 * step_seq)
            assert rt._gripper_cmd_deg == pytest.approx(expected_g, abs=0.1)
            assert last_mit[0] is not None
            assert last_mit[0][3] >= 1.8
            assert math.radians(-280.0) - 1e-6 <= last_mit[0][1] <= 0.0
            assert last_mit[0][2] * abs(last_mit[0][0] - math.radians(fb_fixed)) <= spec["torque"] + 1e-3
            if step_seq * 1.4 > max_delta_deg:
                assert last_mit[0][1] == 0.0

        # Touch >= 0.75 * touch immediately reverts damping back to full m7.kd
        rt.backend.gripper_deg = rt._gripper_cmd_deg
        box["tac"] = TactileFrame(
            seq=20,
            sensor_ok=True,
            v13_verified=True,
            monotonic_ns=time.monotonic_ns(),
            left_force_adc=spec["touch"] * 0.80,
            right_force_adc=spec["touch"] * 0.80,
            total_force_adc=spec["touch"] * 1.60,
            peak_cell_adc=50.0,
        )
        rt._last_cmd_rx_mono = time.monotonic()
        rt._control_step(0.005)
        assert last_mit[0] is not None
        assert last_mit[0][1] == 0.0  # no free-air feedforward after contact
        assert last_mit[0][3] == pytest.approx(float(m7.kd))
        assert not rt._estop_latched
    finally:
        rt.backend.disable(force=True)
        rt.stop()


def test_compute_p1_mit_step_no_chatter_at_small_err_under_jitter():
    from rebot_rt_daemon.mit_v15_core import compute_p1_mit_step

    _, dq_small_err, _ = compute_p1_mit_step(
        target=0.002,
        command=0.0,
        dq_target=0.5,
        dq_prev_send=0.0,
        max_speed=2.0,
        period=0.005,
        elapsed=0.018,
        vel_ff_enable=True,
        vel_ff_scale=0.85,
        foh_enable=True,
        foh_upper_dt_s=0.010,
        watchdog_s=0.040,
        watchdog_tau_s=0.030,
        lpf_tau_s=0.0,
        mit_vel_mode=True,
    )
    assert dq_small_err > 0.0

    _, dq_arrived, _ = compute_p1_mit_step(
        target=0.00005,
        command=0.0,
        dq_target=0.5,
        dq_prev_send=0.0,
        max_speed=2.0,
        period=0.005,
        elapsed=0.018,
        vel_ff_enable=True,
        vel_ff_scale=0.85,
        foh_enable=True,
        foh_upper_dt_s=0.010,
        watchdog_s=0.040,
        watchdog_tau_s=0.030,
        lpf_tau_s=0.0,
        mit_vel_mode=True,
    )
    assert dq_arrived == 0.0


def test_shm_camera_ring_zero_copy_and_skip_depth():
    import uuid
    from rebot_contracts import CameraFrameMeta, ShmCameraRingBuffer

    cam_id = f"test_zc_{uuid.uuid4().hex[:6]}"
    writer = ShmCameraRingBuffer(cam_id, width=64, height=48, slots=2, create=True)
    reader = ShmCameraRingBuffer(cam_id, width=64, height=48, slots=2, create=False)
    try:
        rgb = np.full((48, 64, 3), 123, dtype=np.uint8)
        depth = np.full((48, 64), 0.35, dtype=np.float32)
        meta = CameraFrameMeta(cam_id=cam_id, width=64, height=48, has_depth=True, seq=1, monotonic_ns=time.monotonic_ns())
        writer.write(rgb, depth, meta)

        full = reader.read_latest()
        assert full is not None
        assert full[0].shape == (48, 64, 3) and int(full[0][0, 0, 0]) == 123
        assert full[1] is not None and float(full[1][0, 0]) == pytest.approx(0.35)

        rgb_only = reader.read_latest(include_depth=False)
        assert rgb_only is not None
        assert rgb_only[0].shape == (48, 64, 3) and int(rgb_only[0][0, 0, 0]) == 123
        assert rgb_only[1] is None
    finally:
        reader.close()
        writer.close()
        writer.unlink()
