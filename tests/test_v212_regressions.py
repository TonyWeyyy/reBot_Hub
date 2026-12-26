"""Offline failure injection for the Linux desktop, camera, RT, V15 and gateway."""
from concurrent.futures import ThreadPoolExecutor
import io
import json
import threading
import time
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient

from rebot_contracts import CameraConfig, JointState, SafetyStatus, TactileFrame
from rebot_calib_plugins.tactile_calib import _settle_error
from rebot_gateway import ReBotGatewayContext, create_gateway_app
from rebot_rt_daemon.daemon import ReBotRTDaemon
from rebot_sensor_daemon.cameras.isolated import IsolatedCamera
from scripts import desktop_startup
from test_rt_ipc_isolation import _profile_path
from test_task_scope_palm_twin import profile, twin, action


def test_startup_gate_never_navigates_before_ready(monkeypatch):
    shell = NS(_closing=False, _retry=Mock(), url="http://127.0.0.1:8020",
               _backend_proc=NS(poll=lambda: 1, returncode=1))
    good = dict(ok=True, backend="real", profile_id="station", rt_connected=True)
    responses = [ConnectionRefusedError()] * 160 + [
        io.BytesIO(json.dumps(good | override).encode())
        for override in ({"backend":"mock"}, {"rt_connected":False}, {"camera_errors":{"wrist":"离线"}})]
    opener = Mock()
    opener.open.side_effect = responses
    monkeypatch.setattr(desktop_startup.urllib.request, "build_opener", lambda *_: opener)
    pages, arrivals = [], []
    desktop_startup.wait_ready(shell, "real", "station.yaml", pages.append,
                                lambda url: arrivals.append(opener.open.call_count))
    assert arrivals == [len(responses)]
    assert all(any(issue in p for p in pages) for issue in ("已退出", "占用", "未连接"))


def test_camera_process_roundtrip_and_cancellation():
    cfg = CameraConfig(cam_id="mock", driver="mock", width=128, height=96)
    stop = threading.Event()
    driver = IsolatedCamera(cfg, stop.is_set)
    try:
        driver.open()
        frame = driver.read_frame()
        assert frame.rgb.shape == (96, 128, 3) and frame.depth_m.shape == (96, 128)
        stop.set()
        with pytest.raises(TimeoutError):
            driver.read_frame()
        assert driver.proc is driver.pipe is None
    finally:
        driver.close()


def test_tare_displacement_gate_accepts_encoder_noise_only():
    now = time.monotonic_ns()
    state = JointState(monotonic_ns=now, gripper_deg=285., dq_act_rad_s=[.13]*6)
    sf = SafetyStatus(arm_motionless=True)
    assert not _settle_error(state, sf, 285., now, 285.2)
    assert "移动" in _settle_error(state, sf, 285., now, 282.)
    assert "过期" in _settle_error(state, sf, 285., now+151_000_000)
    sf.arm_motionless = False
    assert "未停稳" in _settle_error(state, sf, 285., now)
    sf.arm_motionless = True
    state.dq_act_rad_s = [.4]*6
    assert "未停稳" in _settle_error(state, sf, 285., now)


@pytest.mark.parametrize("expired", [False, True])
def test_home_only_resumes_with_two_distinct_samples(profile, tmp_path, monkeypatch, expired):
    monkeypatch.setenv("REBOT_ASSETS_ROOT", str(tmp_path))
    rt = ReBotRTDaemon(profile, backend_override="mock", socket_path=tmp_path/"rt.sock", enable_keyboard_evdev=False)
    rt.backend.connect()
    try:
        rt.enable_motors()
        rt.tactile_guard.v13_enabled = rt.tactile_guard.require_verified = True
        rt.backend.q[:] = 0.
        rt.backend.gripper_deg = rt._gripper_cmd_deg = 160.
        rt.shm_tactile = NS(read=lambda: None)
        rt.request_safe_home(disable_on_done=False)
        rt._home_start_t -= .5
        rt._control_step(.005)
        assert rt._home_gap and rt._home_gripper_blocked
        if expired:
            rt._home_gap = (time.monotonic()-.09, None)
        for seq in (1, 2):
            sample = TactileFrame(seq=seq, sensor_ok=True, v13_verified=True, monotonic_ns=time.monotonic_ns())
            rt.shm_tactile.read = lambda: sample
            rt._control_step(.005)
            if seq == 1:
                rt._control_step(.005)
                assert rt._home_gripper_blocked
        assert rt._home_gripper_blocked == expired
        assert rt._home_gap is None
        assert rt._gripper_cmd_deg == pytest.approx(160. if expired else 159.3, abs=.1)
    finally:
        rt.backend.disable(force=True)
        rt.stop()


def test_twin_no_false_arrival_and_preview_rollback(twin):
    s = twin
    assert action(s,"sync")["ok"]
    assert action(s,"preview",payload={"gripper_deg":205.})["ok"]
    assert not action(s,"preview",payload={"q_des_rad":[9.]*6,"gripper_deg":220.})["ok"]
    assert s.operator.checked and s._gripper_des_deg == 205.
    assert action(s,"run")["ok"]
    for _ in range(12):
        s.operator.last_tick -= .02
        s.operator.tick(s.bridge.read_joint_state())
    assert s._armed and s._arm_reason != "REACHED"
    s.operator.tick(s.bridge.read_joint_state().model_copy(update={"gripper_deg":205.}))
    assert not s._armed and s._arm_reason == "REACHED"


def test_twin_stop_invalidates_slow_preview(twin):
    s = twin
    assert action(s,"sync")["ok"]
    entered, resume = threading.Event(), threading.Event()
    def slow(*args):
        entered.set()
        return resume.wait(2)
    s.operator.checker = NS(path_collision_free=slow)
    with ThreadPoolExecutor(1) as pool:
        future = pool.submit(action,s,"preview",payload={"gripper_deg":215.})
        assert entered.wait(1.)
        try:
            assert action(s,"release")["ok"]
        finally:
            resume.set()
        assert not future.result()["ok"]
        assert not s._armed and s._gripper_des_deg != 215.


def test_open_route_exclusion_and_measured_result(tmp_path,monkeypatch):
    monkeypatch.setenv("REBOT_ASSETS_ROOT",str(tmp_path))
    ctx = ReBotGatewayContext(_profile_path(), backend="mock", mock_sensors=True, embedded=True,
                              enable_evdev=False, recordings_dir=tmp_path/"mcap")
    ctx.start()
    try:
        with TestClient(create_gateway_app(ctx)) as client:
            def send(action="open"):
                return client.post("/api/robot/gripper",json={"action":action})
            assert send("close").status_code == 422
            with ctx._gripper_action_lock:
                assert send().status_code == 409
                assert client.post("/api/calib/gripper/jog", json={"delta_deg": 10}).status_code == 409
            ctx.belief.set_held_object("mock block")
            rt = ctx.bridge.rt_daemon
            rt.backend.gripper_deg = rt._gripper_cmd_deg = 150.
            time.sleep(.05)
            result = send()
            assert result.status_code == 200, result.text
            assert not ctx.belief.held_object
            with monkeypatch.context() as patch:
                patch.setattr(ctx.engine, "snapshot", lambda: {"status":"running"})
                assert send().status_code == 409
            assert abs(result.json()["measured_deg"]-result.json()["target_deg"]) <= 4.
            monkeypatch.setattr(ctx.bridge, "read_joint_state",lambda: JointState(gripper_deg=20.))
            monkeypatch.setattr("rebot_grasp_plugins.tactile_pick_place._open_gripper_and_settle",Mock())
            clear = Mock()
            monkeypatch.setattr(ctx.belief, "set_held_object",clear)
            assert send().status_code == 409
            clear.assert_not_called()
    finally:
        ctx.stop()


def test_launch_lock_reused_after_exit(monkeypatch,tmp_path):
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path))
    with desktop_startup.reserve_startup(0):
        assert desktop_startup.reserve_startup(0) is None
    with desktop_startup.reserve_startup(0):
        pass


def test_missing_wrist_blocks_only_dependent_actions():
    from rebot_core import HubRuntimeBridge
    bridge = object.__new__(HubRuntimeBridge)
    sd = bridge.sensor_daemon = NS(background_cameras=True, camera_starting={"wrist_rgbd"},
                                  camera_errors={}, camera_warming=set(), active_cameras=["front"])
    bridge.read_camera_meta = lambda cam, **kw: NS(has_depth=False)
    assert "初始化" in bridge.plugin_camera_issue("grasp.execute_pick", {})
    assert not bridge.plugin_camera_issue("teleop.gripper_set",{})
    assert not bridge.plugin_camera_issue("perception.detect_open_vocab", {"cam_id":"front"})
    sd.camera_errors["wrist_rgbd"] = "拔除"
    assert "拔除" in bridge.camera_unavailable_reason()
    sd.camera_errors.clear()
    sd.camera_starting.clear()
    assert "缺少" in bridge.camera_unavailable_reason()
    sd.active_cameras.append("wrist_rgbd")
    bridge.read_camera_meta = lambda cam, **kw: NS(has_depth=True)
    assert not bridge.camera_unavailable_reason()


def test_exposure_match_and_display_coast():
    from collections import deque
    from rebot_sensor_daemon.daemon import ReBotSensorDaemon
    from rebot_core.tracking_hud import TrackingHud
    from rebot_core.dynamic_scene import DynamicSettings
    from test_v211_tracking import exposure, sample_for
    sd = object.__new__(ReBotSensorDaemon)
    sd._joint_lock, sd._joint_samples = threading.Lock(), deque(maxlen=40)
    now = time.monotonic_ns()
    a = JointState(monotonic_ns=now-45_000_000)
    sd.sample_joints(a)
    assert sd.joint_at_exposure(a.monotonic_ns, JointState(monotonic_ns=now)) is a
    assert sd.joint_at_exposure(a.monotonic_ns, None) is a
    fault = JointState(estop_latched=True, safety_fault_epoch=1)
    assert sd.joint_at_exposure(a.monotonic_ns, fault) is fault
    hud = TrackingHud(DynamicSettings(layers=["pose","masks","path"]))
    for idx in range(60):
        frame = exposure(idx+1, idx*33)
        gap = idx%12 == 11
        result = hud.render(frame, None if gap else sample_for(frame), None, 30.,
                            error="关节反馈缺失" if gap else "")
        assert result["target_box"] and result["display_target"]["coasting"] == gap
    assert result["box_visibility_pct"] == 100 and result["locked_pct"] == pytest.approx(91.67)
    ambiguous = exposure(61,1980)
    sample = sample_for(ambiguous)
    sample["res"].failure_reason = "同类目标身份不确定"
    result = hud.render(ambiguous, sample, None, 30.)
    assert result["display_target"] is None and result["target_box"] is None


@pytest.mark.parametrize("rate",[90.,180.,280.])
def test_palm_rt_bidirectional_slew(profile,tmp_path,monkeypatch,rate):
    from rebot_contracts import RTCommandPacket, ControlMode
    monkeypatch.setenv("REBOT_ASSETS_ROOT", str(tmp_path))
    rt = ReBotRTDaemon(profile,backend_override="mock",socket_path=tmp_path/"palm.sock",enable_keyboard_evdev=False)
    rt.backend.connect()
    try:
        rt.enable_motors()
        rt.tactile_guard.v13_enabled = rt.tactile_guard.require_verified = True
        rt.backend.gripper_deg = rt._gripper_cmd_deg = 210.
        lease = rt.acquire_lease("palm_follow_v14",ControlMode.VISUAL_SERVO)
        q = rt.backend.read_feedback().q_act.tolist()
        durations = []
        seq = 0
        for goal in (150.,210.):
            for tick in range(1,180):
                seq += 1
                packet = RTCommandPacket(robot_id=rt.robot_id,lease_id=lease.lease_id,
                    mode=ControlMode.VISUAL_SERVO,q_des_rad=q,dq_des_rad_s=[0.]*6,
                    gripper_deg=goal,gripper_max_rate_deg_s=rate,max_speed_rad_s=1.,
                    tactile_guard_enabled=True,tactile_force_tier="L4_standard",armed=True)
                sample = TactileFrame(seq=seq,sensor_ok=True,v13_verified=True,monotonic_ns=time.monotonic_ns())
                rt.shm_tactile,rt.shm_cmd = NS(read=lambda:sample),NS(read=lambda:packet)
                rt._last_cmd_rx_mono = time.monotonic()
                prev = rt.backend.gripper_deg
                rt._control_step(.005)
                assert not rt._estop_latched
                assert abs(rt.backend.gripper_deg-prev) <= rate*.005+.0001
                if abs(rt.backend.gripper_deg-goal) <= .01:
                    durations.append(tick*.005)
                    break
        assert len(durations) == 2
        assert max(durations)/min(durations) <= 1.2
        assert durations == pytest.approx([60/rate]*2,abs=.006)
    finally:
        rt.backend.disable(force=True)
        rt.stop()


def test_capture_time_ignores_receive_jitter_and_restarts():
    from rebot_sensor_daemon.cameras.base import CaptureClock
    clock = CaptureClock()
    assert clock.sample(100., 1_000_000_000) == 1_000_000_000
    assert abs(clock.sample(133., 1_080_000_000) - 1_033_000_000) < 100_000
    assert clock.sample(2., 1_100_000_000) == 1_100_000_000
    assert clock.sample(None, 1_120_000_000) == 1_120_000_000


@pytest.mark.parametrize("fault", ["", "moving", "reconnect", "loaded", "stale"])
def test_automatic_tare_with_real_policy(profile, monkeypatch, tmp_path, fault):
    from rebot_calib_plugins import tactile_calib
    from rebot_contracts import v13
    monkeypatch.setattr(tactile_calib, "get_assets_root",lambda:tmp_path)
    monkeypatch.setattr(v13, "installed",lambda _:True)
    robot = profile.primary_robot()
    latest = tmp_path/"calibrations"/robot.robot_id/"tactile_l1_l6_latest.yaml"
    latest.parent.mkdir(parents=True)
    latest.write_bytes(b"previous")
    clock = [10.]
    monkeypatch.setattr(time,"monotonic",lambda: clock[0])
    monkeypatch.setattr(time,"monotonic_ns",lambda: round(clock[0]*1e9))
    monkeypatch.setattr(time,"sleep",lambda dt:clock.__setitem__(0,clock[0]+dt))
    sd = NS(_calibration_lock=threading.Lock(),_pair_epoch=3,robot_cfg=robot,request_tare=Mock(),
            _pair_stage="tare", _verified_pair=False)
    def read_joints():
        if fault == "reconnect" and clock[0] > 10.1:
            sd._pair_epoch += 1
        return JointState(gripper_deg=robot.end_effector.open_deg,
                          dq_act_rad_s=[.13*(-1)**round(clock[0]*50)]*6,
                          monotonic_ns=time.monotonic_ns()-(200_000_000 if fault == "stale" else 0))
    bridge = NS(sensor_daemon=sd, mock_sensors=False,read_joint_state=read_joints,
                read_tactile=lambda:TactileFrame(seq=time.monotonic_ns(),monotonic_ns=time.monotonic_ns(),
                                                 total_force_adc=100. if fault == "loaded" else 0.),
                get_safety_status=lambda:SafetyStatus(motors_enabled=True,arm_motionless=fault!="moving"))
    ctx = NS(bridge=bridge,profile=profile)
    if fault:
        with pytest.raises(ValueError):
            tactile_calib.run_tactile_check(ctx)
        sd.request_tare.assert_not_called()
        assert sd.tare_status["failed"]
    else:
        assert tactile_calib.run_tactile_check(ctx)["next_step"] == "left"
        assert sd.tare_status["stable_ms"] >= 250 and sd.tare_status["samples"] == 15
        assert sd.tare_status["pair_valid_pct"] == 100.
    assert latest.read_bytes() == b"previous"


def _stalled_open(cfg, pipe, buf):
    time.sleep(60)


def test_camera_hung_open_kills_and_reaps(monkeypatch):
    from rebot_sensor_daemon.cameras import isolated
    monkeypatch.setattr(isolated, "_capture", _stalled_open)
    driver = IsolatedCamera(CameraConfig(cam_id="blocked", driver="mock"),lambda:False)
    response = driver._response
    monkeypatch.setattr(driver, "_response", lambda _:response(.2))
    with pytest.raises(TimeoutError):
        driver.open()
    assert driver.pipe is None and driver.proc is None


def test_gripper_release_real_policy_with_fake_sink(tmp_path, monkeypatch):
    from rebot_contracts import ControlMode
    monkeypatch.setenv("REBOT_ASSETS_ROOT",str(tmp_path))
    ctx = ReBotGatewayContext(_profile_path(), backend="mock", mock_sensors=True, embedded=True,
                              enable_evdev=False, recordings_dir=tmp_path/"mcap")
    app = create_gateway_app(ctx)
    url = f"http://127.0.0.1:{ctx.port}"
    sf = SafetyStatus(active_mode=ControlMode.HOLD_GRAVITY, can_feedback_fresh=True)
    opened = []
    def stream(q,**kwargs):
        opened.append(kwargs)
        return {"ok":True, "arrived": True}
    fake = NS(backend_name="real", get_safety_status=lambda:sf,
              read_joint_state=lambda:JointState(motors_enabled=sf.motors_enabled,
                gripper_deg=opened[-1]["gripper_deg"] if opened else 150.),
              gripper_force_release=Mock(), set_tactile_config=Mock(),stream_joint_trajectory=stream)
    monkeypatch.setattr(ctx, "bridge", fake)
    ctx.belief.set_held_object("cup")
    with TestClient(app,base_url=url,client=("127.0.0.1",1234),headers={"Origin":url}) as client:
        def confirmed(path, data, **headers):
            headers.update({"x-rebot-session":"test-desk", "x-rebot-client":"desktop"})
            proposal = client.post(path, json=data, headers=headers)
            if proposal.status_code != 428:
                return proposal
            headers["x-rebot-approval"] = proposal.json()["detail"]["proposal"]["approval_id"]
            return client.post(path, json=data, headers=headers)
        def send(**headers):
            return confirmed("/api/robot/gripper", {"action":"open"}, **headers)
        assert send(origin="http://other").status_code == 403
        assert send().status_code == 409
        sf.motors_enabled = True
        sf.estop_latched = True
        assert send().status_code == 409
        assert not opened and ctx.belief.held_object == "cup"
        sf.estop_latched = False
        fake.get_tactile_guard_status = lambda: {"ok": True, "v13_held": "L4_standard"}
        jog = "/api/calib/gripper/jog"
        assert confirmed(jog, {"delta_deg": 5}).status_code == 409
        assert not opened
        result = send()
        assert result.status_code == 200, result.text
        assert opened[-1]["holder"] == "grasp_pick_open"
        assert opened[-1]["require_arrival"] and ctx.belief.held_object is None
        fake.get_tactile_guard_status = lambda: {"ok": False}
        assert confirmed(jog, {"delta_deg": -5}).status_code == 409
        assert len(opened) == 1


def test_grasp_rejects_workcell_outliers(profile):
    from rebot_grasp_plugins.grasp_planner import target_position_issue
    issue = lambda xyz: target_position_issue(NS(position_base_m=xyz),profile.primary_robot())
    assert not issue([.30,.0,.04])
    for pos in ([.9042,1.0487,.06], [float("nan"),0,.05], [0,0,0]):
        assert issue(pos)


@pytest.mark.parametrize("end", ["resume", "timeout", "contact"])
def test_twin_pair_skew_brakes_without_blind_reclose(twin, end):
    s = twin
    op = s.operator
    assert action(s, "sync")["ok"]
    assert action(s, "preview", payload={"gripper_deg": 100.})["ok"]
    assert action(s, "start")["ok"]

    def tick(frame):
        s.bridge.read_tactile = lambda: frame
        op.last_tick -= .02
        op.tick(s.bridge.read_joint_state())
        return s.bridge.send_rt_command.call_args.args[0]

    def empty(seq):
        return TactileFrame(seq=seq, v13_verified=True, sensor_ok=True, monotonic_ns=time.monotonic_ns())

    tick(empty(1))
    assert tick(empty(2)).gripper_deg < 200.
    paused = tick(TactileFrame(seq=3, sensor_error="pair_skew"))
    assert paused.gripper_deg == 200. and paused.tactile_guard_enabled
    first = empty(4)
    for _ in range(2):
        assert tick(first).gripper_deg == 200. and s._armed
    if end == "timeout":
        op._grip_gap = (time.monotonic()-.09, first, "pair_skew")
        with pytest.raises(ValueError, match="不同步"):
            tick(empty(5))
    elif end == "contact":
        with pytest.raises(ValueError, match="接触"):
            tick(empty(5).model_copy(update={"left_force_adc": 500.}))
    else:
        assert tick(empty(5)).gripper_deg == pytest.approx(198.8)


def test_home_j7_velocity_noise_vs_motion():
    from collections import deque
    rt = NS(_home_j7_window=deque(maxlen=64), _home_j7_lpf=0.)
    fb = NS(gripper_deg=0., can_ok=True)
    def still(i, speed, pos=0.):
        fb.gripper_vel_rad_s = speed
        fb.gripper_deg = pos
        return ReBotRTDaemon._home_gripper_still(rt, fb, i*.005, .005)
    samples = [still(i, (-1)**i*.15, (-1)**i*.08) for i in range(100)]
    assert all(samples[-51:])
    assert not still(100, .31)
    assert not still(101, 0., 1.)
    assert not still(102, float("nan"))
    assert not still(103, .12)


def test_slip_edge_not_replayed_forever_after_unload():
    from rebot_contracts.v13 import SlipMonitor
    monitor = SlipMonitor()
    def pair(i, adc=0., ok=True):
        return TactileFrame(seq=i, monotonic_ns=i*20_000_000, sensor_ok=ok,
                            total_force_adc=adc, left_force_adc=adc)
    assert not monitor.observe_pair(pair(1, 500), True)
    assert monitor.observe_pair(pair(2), True)
    for _ in range(20):
        assert monitor.observe_pair(pair(2), False)
    for i in range(3, 14):
        assert monitor.observe_pair(pair(i), False)
    assert not monitor.observe_pair(pair(14, ok=False), False)
    for i in range(15, 29):
        assert monitor.observe_pair(pair(i), False)
    assert not monitor.observe_pair(pair(29), False)
    assert not monitor.observe_pair(pair(30, 500), True)
    assert not monitor.observe_pair(pair(31, 300), True)
    assert monitor.observe_pair(pair(32, 250), True)
    for i in range(33, 60):
        assert monitor.observe_pair(pair(i, 250), False)


def test_raw_tare_diagnoses_without_overwriting_baseline(monkeypatch):
    import numpy as np
    from rebot_sensor_daemon.tactile.sen0705_rs485 import SEN0705TactileDriver
    driver = SEN0705TactileDriver()
    driver.require_v13 = True
    driver._baseline_l.fill(2.)
    zero = np.zeros((4, 8))
    for pair, skew, label in [((None, zero), 0., "左指"), ((None, None), 35., "35.0 ms"),
                              ((zero + 3, zero), 0., "96.0")]:
        driver.pair_skew_ms = skew
        monkeypatch.setattr(driver, "_read_pair_raw", lambda: pair)
        with pytest.raises(RuntimeError, match=label):
            driver.tare(samples=1)
        assert (driver._baseline_l == 2.).all()


def test_late_release_does_not_mask_twin_fault_or_stop_next_owner(twin):
    s = twin
    old = action(s, "sync")["session"]
    s._last_error = "双指采样不同步"
    s.operator.halt(s._last_error, forget=True)
    pulse = action(s, "pulse", token=old)
    assert not pulse["ok"] and pulse["session_ended"] and s._last_error in pulse["error"]
    assert action(s, "release", token=old) == {"ok": True, "session_ended": True}
    new = action(s, "sync")["session"]
    assert new != old and action(s, "arm_live")["ok"]
    assert not action(s, "release", token=old)["ok"]
    assert s._armed and s.operator.token == new


def test_twin_one_minute_reversals_and_watchdog(twin, monkeypatch):
    """Virtual 50 Hz clock, actual preview checker, in-memory joint and J7 feedback."""
    from rebot_teleop_plugins import twin_hold

    op, bridge = twin.operator, twin.bridge
    reference = list(bridge.read_joint_state().q_act_rad)
    q, angle = reference.copy(), 200.
    mono, wall = time.monotonic(), time.time()
    clock = NS(monotonic=lambda: mono, monotonic_ns=lambda: round(mono*1e9), time=lambda: wall)
    monkeypatch.setattr(twin_hold, "time", clock)
    bridge.read_joint_state = lambda: JointState(q_act_rad=q, motors_enabled=True, gripper_deg=angle,
                                                monotonic_ns=clock.monotonic_ns())

    def command(kind, **kwargs):
        kwargs.setdefault("sent_ms", round(wall*1000))
        result = action(twin, kind, **kwargs)
        assert result["ok"], result

    def send(packet):
        nonlocal angle, q
        angle, q = packet.gripper_deg, packet.q_des_rad

    def tactile():
        nonlocal skews
        skew = tick % 100 == 4
        skews += int(skew)
        return TactileFrame(seq=tick+1, sensor_error="pair_skew" if skew else "",
                            sensor_ok=not skew, v13_verified=True, monotonic_ns=time.monotonic_ns())

    bridge.send_rt_command = send
    bridge.read_tactile = tactile
    command("sync")
    command("arm_live")
    skews = 0
    for tick in range(3000):
        wall += .02
        mono += .02
        if tick % 5 == 0:
            command("pulse", seq=tick//5+1, sent_ms=round(wall*1000) - tick % 141)
        if tick % 10 == 0:
            target = reference.copy()
            target[0] += .04 if tick % 20 == 0 else -.04
            command("preview", live=True, payload={"mode": "JOINT", "q_des_rad": target,
                                                   "gripper_deg": 184. if tick % 20 == 0 else 214.})
        op.tick(bridge.read_joint_state())
        assert twin._armed
    assert skews == 30
    command("release")
    assert not twin._armed and not twin._lease_id
    command("sync")
    command("arm_live")
    op.tick(bridge.read_joint_state())
    mono += .3501
    with pytest.raises(ValueError, match="WATCHDOG_TIMEOUT"):
        op.tick(bridge.read_joint_state())
    op.halt("WATCHDOG_TIMEOUT", forget=True)
    assert not twin._armed and not twin._lease_id
