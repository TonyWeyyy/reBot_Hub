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
        with pytest.raises(RuntimeError,match="right_wall"):
            rt.acquire_lease("grasp_pick",ControlMode.TRAJ_TRACK)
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
    assert not action(s,"pulse",token="f"*48)["ok"] and s._armed
    assert not action(s,"pulse",seq=s.operator.seq)["ok"] and not s._armed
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
    assert cfg.safety.workspace_min[1] == -.38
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
        time.sleep(.24)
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
    assert not sf.right_wall_verified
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
