"""Commissioning and graph preflight against a temporary asset root. Never start hardware."""
import json
import time
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from fastapi.testclient import TestClient

from rebot_contracts import ExecutionMode, JointState, SafetyStatus, get_hub_root
from rebot_contracts.workspace import MotionSafetyScope, RightWall, task_scope
from rebot_gateway import ReBotGatewayContext, create_gateway_app
from rebot_rt_daemon.backends import RealB601RSBackend
from rebot_rt_daemon.daemon import ReBotRTDaemon

URL = "/api/motors/right_wall/acceptance"
ORIGIN = "http://127.0.0.1:8080"


@pytest.fixture
def station(tmp_path, monkeypatch):
    monkeypatch.setenv("REBOT_ASSETS_ROOT", str(tmp_path))
    ctx = ReBotGatewayContext(get_hub_root()/"configs/profiles/b601_rs_workstation.yaml",
                             backend="mock", socket_path=tmp_path/"test.sock",
                             recordings_dir=tmp_path/"rec", datasets_root=tmp_path/"ds",
                             rl_checkpoints_root=tmp_path/"rl", generated_plugins_dir=tmp_path/"gen")
    backend = Mock(spec=RealB601RSBackend)
    backend.enabled = False
    backend.can_feedback_fresh = True
    backend.feedback_sample_time = time.monotonic()
    backend.feedback_ids = tuple(range(1, 8))
    backend.can_ifindex = 42
    backend.last_reply_time = 1.0
    rt = ReBotRTDaemon(ctx.profile, backend_override="mock", backend_instance=backend,
                       socket_path=tmp_path/"rt.sock", enable_keyboard_evdev=False)
    ctx.bridge.backend_name = "real"
    ctx.bridge._rpc_client = SimpleNamespace(call=rt._handle_rpc)
    client = TestClient(create_gateway_app(ctx), base_url=ORIGIN, client=("127.0.0.1", 32000),
                        headers={"origin": ORIGIN})
    record = dict(signature=rt.right_wall.signature, minus_y_confirmed=True, envelope_confirmed=True,
                  loaded_stop_verified=True, margin_m=.032, latency_s=.066, min_decel_rad_s2=2.7)
    yield ctx, rt, client, record
    backend.connect.assert_not_called()
    backend.enable.assert_not_called()


def test_right_wall_real_graph_rejected_before_approval_or_replay(station):
    ctx, rt, client, record = station
    graph = ctx.skill_loader.load_workflow("auto_gravity_friction_calib")
    ctx.agent._register_pending_graph(graph)
    ctx.engine.start_async = Mock(side_effect=AssertionError("must not start graph"))
    approval = client.post("/api/agent/approve", json={"graph_id":graph.graph_id, "execution_mode":"REAL_AUTO"})
    assert approval.status_code == 409 and "现场验收" in approval.json()["detail"]
    assert graph.graph_id in ctx.agent.pending_graphs
    ctx.engine.check_wall_preflight(graph, ExecutionMode.REAL_DRY_RUN)
    graph.execution_mode = ExecutionMode.REAL_STEP
    replay = client.post("/api/graph/run", json={"graph":graph.model_dump(mode="json")})
    assert replay.status_code == 409 and "right_wall" in replay.text
    ctx.engine.start_async.assert_not_called()
    graph.nodes = graph.nodes[-1:]
    for plugin in ("calibration.auto_handeye","visual_servo.palm_follow_v14","teleop.digital_twin_v15"):
        graph.nodes[0].plugin = plugin
        ctx.engine.check_wall_preflight(graph)
    graph.nodes[0].plugin = "calibration.dynamic_sdp_sysid"
    graph.nodes[0].params = {"phase":"preflight"}
    ctx.engine.check_wall_preflight(graph)
    graph.nodes[0].params = {"phase":"half_speed_test"}
    with pytest.raises(ValueError, match="right_wall"):
        ctx.engine.check_wall_preflight(graph)


def test_local_measurements_persist_and_do_not_verify_gravity(station):
    ctx, rt, client, record = station
    robot = ctx.profile.primary_robot()
    # This workstation may already carry a verified gravity calibration.
    robot.calibration_status.gravity_stale = True
    robot.calibration_status.gravity_verified_digest = ""
    path = RightWall.acceptance_path(robot)
    assert rt.right_wall.asset_pair_ok and not path.exists()
    assert client.post(URL, headers={"origin":"https://outside.example"}, json=record).status_code == 403
    assert client.post(URL, json=record | {"loaded_stop_verified":1}).status_code == 422
    for invalid in ({"minus_y_confirmed":False}, {"signature":"f"*64}, {"margin_m":.005},
                    {"min_decel_rad_s2":0}, {"latency_s":.01}):
        assert client.post(URL, json=record | invalid).status_code == 409
    assert not path.exists()
    response = client.post(URL, json=record)
    assert response.status_code == 200, response.text
    status = ctx.bridge.get_safety_status()
    assert status.right_wall_verified and not status.motors_enabled and status.gravity_stale
    assert status.right_wall_measurements["margin_m"] == record["margin_m"]
    assert rt.right_wall.delay == record["latency_s"] and rt.right_wall.decel == record["min_decel_rad_s2"]
    graph = ctx.skill_loader.load_workflow("auto_gravity_friction_calib")
    with pytest.raises(ValueError, match="标定规划尚未"):
        ctx.engine.check_wall_preflight(graph, ExecutionMode.REAL_AUTO)
    from rebot_contracts.gravity_commissioning import save_gravity_release
    save_gravity_release(robot, rt.right_wall.signature, 40, "a" * 64, field_verified=True,
                         field_evidence=dict(step_count=100, min_clearance_m=.12, min_prediction_m=.07,
                                             max_velocity_rad_s=.3, hover_count=3, max_hover_sag_deg=1.,
                                             max_hover_drop_mm=4., max_hover_rise_mm=3.))
    ctx.engine.check_wall_preflight(graph, ExecutionMode.REAL_AUTO)
    reloaded = RightWall.from_robot(robot)
    assert reloaded.check_acceptance(robot)
    assert client.post(URL, json=record | {"margin_m":.041}).status_code == 200
    old = next((path.parent/"right_wall_history").glob("*.json"))
    assert json.loads(old.read_text())["margin_m"] == .032
    path.write_text("bad json")
    assert not reloaded.check_acceptance(robot) and "格式" in reloaded.acceptance_reason
    path.write_text(json.dumps(record | {"signature":"other"}))
    assert not reloaded.check_acceptance(robot) and "签名" in reloaded.acceptance_reason


def test_commission_interlocks(station):
    ctx, rt, client, record = station
    for obj, key, unsafe in [(rt.backend,"enabled",True), (rt.backend,"can_feedback_fresh",False),
                             (rt.backend,"feedback_ids",(1,2)), (rt,"_estop_latched",True),
                             (rt,"_bus_released",True), (rt,"_assembly_busy",True),
                             (rt._lease,"lease_id","busy")]:
        old = getattr(obj,key)
        setattr(obj,key,unsafe)
        assert not rt._handle_rpc({"op":"commission_right_wall","record":record})["ok"]
        setattr(obj,key,old)
    ctx.bridge.backend_name = "mujoco"
    assert client.post(URL, json=record).status_code == 409
    assert not RightWall.acceptance_path(rt.robot_cfg).exists()


def test_only_standard_ready_uses_protected_gravity_lease(station):
    from rebot_teleop_plugins.jog_controller import teleop_move_ready
    ctx, rt, _, _ = station
    pose = ctx.profile.primary_robot().home_joints_rad
    sample = JointState(q_act_rad=pose, motors_enabled=True, gripper_deg=193.)
    send = Mock(return_value={"ok":True})
    bridge = SimpleNamespace(backend_name="real", read_joint_state=lambda:sample,
        get_safety_status=lambda:SafetyStatus(motors_enabled=True), stream_joint_trajectory=send)
    plugin = SimpleNamespace(profile=ctx.profile, execution_mode=ExecutionMode.REAL_AUTO, bridge=bridge,
                             calibration_ready=True, cancel_event=None, vision_config_store=None,
                             prepared_gravity_plan={"ready_legs": [{"q": pose, "speed": .3}],
                                                    "ready_checker": SimpleNamespace(segment_safe=Mock(return_value=True))})
    token = task_scope.set(MotionSafetyScope.CALIBRATION)
    try:
        assert not teleop_move_ready(plugin, {"q_target_rad":pose}).ok
        assert not teleop_move_ready(plugin, {"close_gripper":True}).ok
        send.assert_not_called()
        assert teleop_move_ready(plugin, {"max_speed_rad_s":.4}).ok
        kw = send.call_args.kwargs
        assert kw["holder"] == "auto_gravity_sysid" and kw["require_arrival"]
        assert kw["max_speed_rad_s"] == .30 and kw["gripper_deg"] == 193.
        plugin.calibration_ready = False
        assert teleop_move_ready(plugin, {}).ok
        assert send.call_args.kwargs["holder"] == "teleop_ready"
    finally:
        task_scope.reset(token)


def test_dynamic_measured_entry_keeps_full_state(station, monkeypatch):
    from rebot_calib_plugins import plugin_entry as module
    ctx, rt, _, record = station
    rt.commission_right_wall(record)
    q = ctx.profile.primary_robot().home_joints_rad
    bridge = SimpleNamespace(backend_name="real", read_joint_state=lambda:JointState(
        q_act_rad=q, motors_enabled=True, gripper_deg=165.),
        get_safety_status=lambda:SafetyStatus(motors_enabled=True),
        get_calibration_runtime=rt.get_calibration_runtime,
        stream_joint_trajectory=Mock(return_value={"ok":False,"error":"test_stop"}))
    plugin = SimpleNamespace(profile=ctx.profile, execution_mode=ExecutionMode.REAL_AUTO, bridge=bridge,
                             cancel_event=None, log_fn=Mock())
    generate = Mock(side_effect=lambda *a, **kw: dict(
        train={"q":np.array([q])}, val={"q":np.array([q])},
        preflight_report=dict(ok=True, train_duration_s=1., val_duration_s=1., max_vel_rad_s=.5,
                              max_acc_rad_s2=1.75, min_margin_rad=.1, self_collision_violations=0)))
    monkeypatch.setattr(module,"generate_fourier_excitation_trajectories", generate)
    monkeypatch.setattr(module, "excitation_quality", lambda *a: dict(sufficient=True, issues=[]))
    run = module._run_dynamic_sdp_sysid_plugin
    assert run(plugin, {"phase":"half_speed_test"}).error == "preflight_required"
    assert run(plugin, {"phase":"preflight"}).ok
    assert [call.kwargs["max_vel"] for call in generate.call_args_list] == [1., .5]
    assert run(plugin, {"phase":"full_collect_and_id"}).error == "half_speed_required"
    bridge.stream_joint_trajectory.assert_not_called()
    res = run(plugin, {"phase":"half_speed_test"})
    assert run(plugin, {"phase":"full_collect_and_id"}).error == "half_speed_required"
    assert run(plugin, {"phase":"half_speed_test", "n_train_segments":3}).error == "preflight_required"
    assert not res.ok and res.error == "test_stop"
    assert generate.call_args.kwargs["wall_margin_m"] == record["margin_m"]
    assert bridge.stream_joint_trajectory.call_args.kwargs["gripper_deg"] == 165.
    rt.set_mit_gains([50., 51., 52., 25., 20., 15.], [5., 5., 5., 1., .8, .5], [6., 6., 6., 1., .8, .5])
    assert run(plugin, {"phase":"half_speed_test"}).error == "preflight_required"
    bridge.get_calibration_runtime = lambda: {"ok": True}
    with pytest.raises(RuntimeError, match="控制版本"):
        run(plugin, {"phase":"half_speed_test"})


def test_passive_start_check_separates_boundary_from_self_collision(station, monkeypatch):
    ctx, rt, client, _ = station
    start = [-.0303, .0023, -.0015, .0031, .0115, -.0065]
    snap = dict(ok=True, motors_enabled=False, q_act_rad=start)
    monkeypatch.setattr(ctx.bridge, "get_motor_telemetry_snapshot", lambda: snap)
    preview = "/api/motors/right_wall/preview"
    result = client.post(preview)
    assert result.status_code == 200
    data = result.json()
    assert data["wall_clear"] and not data["measured_margin"]
    assert data["clearance_mm"] == pytest.approx(240, abs=.1)
    assert set(data["collision"].split("/")) == {"link2","link5"}
    snap["q_act_rad"] = ctx.profile.primary_robot().home_joints_rad
    assert client.post(preview).json()["collision"] == ""
    snap["q_act_rad"] = None
    assert client.post(preview).status_code == 409
    assert not RightWall.acceptance_path(rt.robot_cfg).exists()
    rt.backend.enable.assert_not_called()


def test_agent_right_wall_unverified_locks_protected_cards_to_dry_run(station, monkeypatch):
    ctx, rt, _, record = station
    reg = ctx.agent.tool_registry
    monkeypatch.setattr(ctx.agent.llm_router, "has_live_llm", lambda: False)
    st_res = reg.execute("inspect_robot_state", {}, execution_mode=ExecutionMode.REAL_DRY_RUN)
    assert st_res.ok and st_res.data["right_wall_verified"] is False
    assert st_res.data["right_wall_reason"]
    assert "待现场验收" in st_res.summary

    cal_res = reg.execute("inspect_calibration_and_dynamics", {}, execution_mode=ExecutionMode.REAL_DRY_RUN)
    assert cal_res.ok and cal_res.data["right_wall_verified"] is False
    assert any("右侧 340 mm 边界" in a for a in cal_res.data["anomalies"])

    # Habit skill route for gravity calibration must lock to REAL_DRY_RUN and omit real-run actions.
    habit_resp = ctx.agent.handle_chat("自动重力补偿与摩擦辨识", execution_mode=ExecutionMode.REAL_AUTO)
    assert habit_resp.proposed_graph is not None
    assert habit_resp.proposed_graph.execution_mode == ExecutionMode.REAL_DRY_RUN
    assert habit_resp.approval_card is not None
    assert habit_resp.approval_card.actions == ["open_wall_acceptance", "approve_run_sim", "cancel"]
    assert any(f["name"] == "右侧边界门禁" for f in habit_resp.approval_card.fields)

    # Tool-driven skill proposal must enforce the same right-wall Dry-Run lock.
    prop_res = reg.execute(
        "propose_skill_execution",
        {"skill_name": "auto_gravity_friction_calib", "execution_mode": "REAL_AUTO"},
        execution_mode=ExecutionMode.REAL_AUTO,
    )
    assert prop_res.ok and prop_res.data["right_wall_blocked"] is True
    assert prop_res.proposed_graph is not None
    assert prop_res.proposed_graph.execution_mode == ExecutionMode.REAL_DRY_RUN
    assert prop_res.card is not None
    assert prop_res.card.actions == ["open_wall_acceptance", "approve_run_sim", "cancel"]
    assert any(f["name"] == "右侧边界门禁" for f in prop_res.card.fields)

    # Custom task graph containing a protected grasp plugin must also lock.
    cust_res = reg.execute(
        "propose_custom_task_graph",
        {"name": "pick_test", "nodes": [{"id": "p1", "plugin": "grasp.execute_pick", "params": {}}]},
        execution_mode=ExecutionMode.REAL_AUTO,
    )
    assert cust_res.ok and cust_res.data["right_wall_blocked"] is True
    assert cust_res.proposed_graph is not None
    assert cust_res.proposed_graph.execution_mode == ExecutionMode.REAL_DRY_RUN
    assert cust_res.card is not None
    assert cust_res.card.actions == ["open_wall_acceptance", "approve_run_sim", "cancel"]

    # Non-protected skills remain unaffected.
    he_res = reg.execute(
        "propose_skill_execution",
        {"skill_name": "auto_handeye_calibration", "execution_mode": "REAL_DRY_RUN"},
        execution_mode=ExecutionMode.REAL_DRY_RUN,
    )
    assert he_res.ok and not he_res.data.get("right_wall_blocked")
    assert he_res.card is not None and "approve_run_real" in he_res.card.actions

    # After valid local commissioning, protected skills offer real execution again.
    rt.commission_right_wall(record)
    after_dry = reg.execute(
        "propose_skill_execution",
        {"skill_name": "auto_gravity_friction_calib", "execution_mode": "REAL_DRY_RUN"},
        execution_mode=ExecutionMode.REAL_DRY_RUN,
    )
    assert after_dry.ok and not after_dry.data.get("right_wall_blocked")
    assert after_dry.card is not None and "approve_run_real" in after_dry.card.actions

    after_auto = reg.execute(
        "propose_skill_execution",
        {"skill_name": "auto_gravity_friction_calib", "execution_mode": "REAL_AUTO"},
        execution_mode=ExecutionMode.REAL_AUTO,
    )
    assert after_auto.ok and not after_auto.data.get("right_wall_blocked")
    assert after_auto.card is not None and after_auto.card.actions == ["approve_run", "edit_in_graph", "cancel"]


def test_folded_start_preview_and_move_ready_guidance(station, monkeypatch):
    from rebot_teleop_plugins.jog_controller import teleop_move_ready

    ctx, rt, client, _ = station
    folded = [-.0303, .0023, -.0015, .0031, .0115, -.0065]
    snap = dict(ok=True, motors_enabled=False, q_act_rad=folded)
    monkeypatch.setattr(ctx.bridge, "get_motor_telemetry_snapshot", lambda: snap)
    preview_url = "/api/motors/right_wall/preview"
    res_folded = client.post(preview_url)
    assert res_folded.status_code == 200
    data_folded = res_folded.json()
    assert data_folded["folded_start_hint"] is True
    assert len(data_folded["q_act_deg"]) == 6
    assert set(data_folded["collision"].split("/")) == {"link2", "link5"}

    snap["q_act_rad"] = ctx.profile.primary_robot().home_joints_rad
    data_home = client.post(preview_url).json()
    assert data_home["collision"] == ""
    assert data_home["folded_start_hint"] is False
    assert len(data_home["q_act_deg"]) == 6

    # Real folded-dock starts (link2/link5 sub-mm convex-hull graze at step 0 only)
    # must automatically pass protected calibration unfold and move toward home.
    rest_1933 = [-0.0046, 0.0008, -0.0031, 0.0004, -0.0272, -0.0169]
    deep_bad = [0.0, 0.0, -0.10, 0.0, 0.0, 0.0]
    send = Mock(return_value={"ok": True})
    sample = JointState(q_act_rad=folded, motors_enabled=True, gripper_deg=193.)
    bridge = SimpleNamespace(
        backend_name="real",
        read_joint_state=lambda: sample,
        get_safety_status=lambda: SafetyStatus(motors_enabled=True),
        stream_joint_trajectory=send,
    )
    plugin = SimpleNamespace(
        profile=ctx.profile,
        execution_mode=ExecutionMode.REAL_AUTO,
        bridge=bridge,
        calibration_ready=True,
        cancel_event=None,
        vision_config_store=None,
        prepared_gravity_plan={
            "ready_legs": [{"q": ctx.profile.primary_robot().home_joints_rad, "speed": .3}],
            "ready_checker": SimpleNamespace(segment_safe=Mock(return_value=True)),
        },
    )
    token = task_scope.set(MotionSafetyScope.CALIBRATION)
    try:
        for dock_q in (folded, rest_1933):
            send.reset_mock()
            sample = JointState(q_act_rad=dock_q, motors_enabled=True, gripper_deg=193.)
            out = teleop_move_ready(plugin, {"max_speed_rad_s": 0.3})
            assert out.ok, out.summary
            assert send.call_count == 1
            assert send.call_args.kwargs["holder"] == "auto_gravity_sysid"

        # Genuine deep collision must still be strictly rejected.
        send.reset_mock()
        sample = JointState(q_act_rad=deep_bad, motors_enabled=True, gripper_deg=193.)
        bad_out = teleop_move_ready(plugin, {"max_speed_rad_s": 0.3})
        assert not bad_out.ok
        assert bad_out.error.startswith("unsafe_calibration_ready:")
        send.assert_not_called()
    finally:
        task_scope.reset(token)


def test_wall_brake_probe_direction_interlocks_and_preview_fields(station, monkeypatch):
    ctx, rt, client, _ = station
    folded = [-.0303, .0023, -.0015, .0031, .0115, -.0065]
    home = list(ctx.profile.primary_robot().home_joints_rad)
    snap = dict(ok=True, motors_enabled=False, q_act_rad=folded)
    monkeypatch.setattr(ctx.bridge, "get_motor_telemetry_snapshot", lambda: snap)

    preview_url = "/api/motors/right_wall/preview"
    probe_start_url = "/api/motors/right_wall/brake_probe/start"

    res_folded = client.post(preview_url)
    assert res_folded.status_code == 200
    d_folded = res_folded.json()
    assert d_folded["wall_limit_mm"] == 340.0
    assert d_folded["brake_probe_clearance_ok"] is False
    assert d_folded["brake_probe_direction"] == 0
    assert d_folded["brake_probe_hint"]

    snap["q_act_rad"] = home
    res_home = client.post(preview_url)
    assert res_home.status_code == 200
    d_home = res_home.json()
    assert d_home["wall_limit_mm"] == 340.0
    assert d_home["brake_probe_clearance_ok"] is True
    assert d_home["brake_probe_direction"] == 1
    assert d_home["brake_probe_hint"] == ""

    # Refuse poses close to the right wall
    near_wall = [1.227, 2.067, 1.567, -1.061, 1.258, -0.412]
    d_near, _, msg_near = rt.right_wall.choose_safe_j1_brake_direction(near_wall, rt.shield.q_min, rt.shield.q_max)
    assert d_near == 0 and "警戒面" in msg_near

    # Non-local origin rejected
    assert client.post(probe_start_url, headers={"origin": "https://outside.example"}).status_code == 403
    # Disabled motors rejected
    assert client.post(probe_start_url).status_code == 409

    # Even if enabled, folded self-colliding start is rejected
    rt.backend.enabled = True
    snap["motors_enabled"] = True
    snap["q_act_rad"] = folded
    assert client.post(probe_start_url).status_code == 409

    # E-stop and active lease rejected on RT daemon
    snap["q_act_rad"] = home
    rt._estop_latched = True
    assert client.post(probe_start_url).status_code == 409
    rt._estop_latched = False
    old_lease = rt._lease.lease_id
    rt._lease.lease_id = "busy_lease"
    assert not rt.start_right_wall_brake_probe()["ok"]
    rt._lease.lease_id = old_lease

    # GET /status omits Origin in same-origin browser requests and must succeed locally,
    # while still blocking cross-origin and simulated-remote requests.
    probe_status_url = "/api/motors/right_wall/brake_probe/status"
    no_origin_client = TestClient(create_gateway_app(ctx), base_url=ORIGIN, client=("127.0.0.1", 32000))
    assert no_origin_client.get(probe_status_url).status_code == 200
    assert no_origin_client.get(probe_status_url, headers={"origin": "https://outside.example"}).status_code == 403
    assert no_origin_client.get(probe_status_url, headers={"x-rebot-simulate-remote": "1"}).status_code == 403

    # Non-real backend rejected
    ctx.bridge.backend_name = "mujoco"
    assert client.post(probe_start_url).status_code == 409
    rt.backend.enabled = False
    assert not RightWall.acceptance_path(rt.robot_cfg).exists()


def test_wall_brake_probe_mujoco_closed_loop_measures_valid_acceptance(tmp_path, monkeypatch):
    import time as _time
    from rebot_contracts import load_profile

    monkeypatch.setenv("REBOT_ASSETS_ROOT", str(tmp_path))
    profile = load_profile(get_hub_root() / "configs/profiles/b601_rs_workstation.yaml")
    robot = profile.primary_robot()
    rt = ReBotRTDaemon(profile, backend_override="mujoco", socket_path=tmp_path / "probe.sock",
                       enable_keyboard_evdev=False)
    rt.backend.connect()
    try:
        q_home = np.asarray(robot.home_joints_rad, dtype=float)
        rt.backend.data.qpos[:6] = q_home
        rt.backend.data.qvel[:6] = 0.0
        rt.enable_motors()
        start_res = rt.start_right_wall_brake_probe()
        assert start_res["ok"] is True and start_res["active"] is True
        assert start_res["direction"] == 1

        res = start_res
        for i in range(700):
            rt._control_step(0.005)
            _time.sleep(0.003)
            if i % 5 == 0:
                res = rt.get_right_wall_brake_probe()
                if res["done"]:
                    break
        assert res["ok"] is True, res
        assert res["done"] is True and not res["aborted"]
        assert res["direction"] == 1
        assert res["min_clearance_mm"] >= 120.0
        assert 0.035 <= res["recommended_latency_s"] <= 0.500
        assert 0.40 <= res["recommended_min_decel_rad_s2"] <= 3.50
        q_after = rt.backend.read_feedback().q_act
        assert float(np.max(np.abs(q_after[1:6] - q_home[1:6]))) < 0.05

        rec = dict(
            signature=rt.right_wall.signature,
            minus_y_confirmed=True,
            envelope_confirmed=True,
            loaded_stop_verified=True,
            margin_m=0.040,
            latency_s=res["recommended_latency_s"],
            min_decel_rad_s2=res["recommended_min_decel_rad_s2"],
        )
        margin, delay, decel = rt.right_wall.validate_acceptance(robot, rec)
        assert margin == pytest.approx(0.040)
        assert delay == res["recommended_latency_s"]
        assert decel == res["recommended_min_decel_rad_s2"]
    finally:
        rt.backend.disable(force=True)
        rt.stop()


def test_gravity_plan_acceptance_requires_local_preview_and_field_checks(station, monkeypatch):
    from rebot_calib_plugins import gravity_safety
    from rebot_calib_plugins import plugin_entry
    from rebot_calib_plugins import gravity_field_check
    from rebot_calib_plugins import two_stage_sysid
    import time
    from rebot_contracts.gravity_commissioning import gravity_release

    ctx, rt, client, record = station
    rt.commission_right_wall(record)
    robot = ctx.profile.primary_robot()
    home = list(robot.home_joints_rad)
    plan = {"visits": [{"pose_id": i, "transit": [], "target_q": home, "target_speed": .1} for i in range(4)],
            "probes": [], "validation": [home] * 3,
            "validation_legs": [[{"q": home, "speed": .1}]] * 3,
            "diag": {"base_regressor_rank": 10, "base_regressor_cond": 4.42}}
    monkeypatch.setattr(plugin_entry, "_build_pinocchio_model", lambda robot: object())
    monkeypatch.setattr(gravity_safety, "prepare_gravity_motion", lambda *a, **k: plan)
    monkeypatch.setattr(gravity_safety, "schedule_preview", lambda start, p: [home, home])
    monkeypatch.setattr(gravity_field_check, "offline_plan_evidence", lambda p, w, s: dict(
        mode="preview_only", step_count=0, spot_checked=0, hover_count=0,
        min_clearance_m=.12, min_prediction_m=.07, max_velocity_rad_s=.28))
    monkeypatch.setattr(two_stage_sysid, "MuJoCoSelfCollisionChecker",
                        lambda *a, **k: SimpleNamespace(wall=SimpleNamespace(margin=.04)))
    base = "/api/calib/gravity_plan"
    assert client.post(base + "/acceptance", json={
        "num_poses": 40, "report_digest": "a" * 64, "boundary_verified": True,
        "feedback_verified": True,
    }).status_code == 409
    assert client.post(base + "/preview", headers={"origin": "https://outside.example"},
                       json={"num_poses": 40}).status_code == 403
    # Preview works when motors are disabled and pushes shadow trajectory.
    response = client.post(base + "/preview", json={"num_poses": 40})
    assert response.status_code == 200, response.text
    body = response.json()
    digest = body["report_digest"]
    assert body["shadow_pushed"] is True
    assert body["min_clearance_mm"] == pytest.approx(120.0)
    assert body["min_prediction_mm"] == pytest.approx(70.0)
    assert 1 <= body["steps_total"] <= 3
    assert ctx.belief.shadow_trajectory
    status_resp = client.get(base + "/status")
    assert status_resp.status_code == 200
    assert status_resp.json()["active_reports"]["40"]["report_digest"] == digest

    # Direct sign-off after preview succeeds without running optional spot checks.
    payload = dict(num_poses=40, report_digest=digest, boundary_verified=True,
                   feedback_verified=True)
    assert client.post(base + "/acceptance", json=payload | {"feedback_verified": False}).status_code == 409
    assert not gravity_release(robot, rt.right_wall.signature, {"num_poses": 40})[0]
    assert client.post(base + "/acceptance", json=payload).status_code == 200
    assert gravity_release(robot, rt.right_wall.signature, {"num_poses": 40})[0]
    assert not ctx.belief.shadow_trajectory

    # Re-preview while motors are enabled, run optional spot check from non-home zero pose, then accept.
    enabled = [True]
    get_status = ctx.bridge.get_safety_status
    epoch = [get_status().safety_fault_epoch]
    monkeypatch.setattr(ctx.bridge, "get_safety_status", lambda: get_status().model_copy(update={
        "motors_enabled": enabled[0], "can_feedback_fresh": True, "can_feedback_count": 7,
        "safety_fault_epoch": epoch[0]}))
    monkeypatch.setattr(ctx.bridge, "read_joint_state", lambda: JointState(
        q_act_rad=[0.0] * 6, q_cmd_rad=[0.0] * 6, motors_enabled=True, monotonic_ns=time.monotonic_ns()))
    response2 = client.post(base + "/preview", json={"num_poses": 40})
    assert response2.status_code == 200, response2.text
    digest2 = response2.json()["report_digest"]
    execute = Mock(return_value=dict(min_clearance_m=.11, min_prediction_m=.065, max_velocity_rad_s=.20))
    monkeypatch.setattr(gravity_field_check, "run_field_step", execute)
    step = dict(num_poses=40, report_digest=digest2, step_index=0)
    assert client.post(base + "/step", json=step | {"step_index": 1}).status_code == 409
    assert client.post(base + "/step", headers={"origin": "https://outside.example"}, json=step).status_code == 403
    r = client.post(base + "/step", json=step)
    assert r.status_code == 200, r.text
    assert r.json()["evidence"]["mode"] == "spot_check"
    assert r.json()["evidence"]["spot_checked"] == 1
    assert execute.call_count == 1
    payload2 = dict(num_poses=40, report_digest=digest2, boundary_verified=True, feedback_verified=True)
    epoch[0] += 1
    assert client.post(base + "/acceptance", json=payload2).status_code == 409
    epoch[0] -= 1
    assert client.post(base + "/acceptance", json=payload2).status_code == 200
    assert gravity_release(robot, rt.right_wall.signature, {"num_poses": 40})[0]
    ctx.engine.real_motion_interlock()
    from rebot_contracts.gravity_commissioning import invalidate_gravity_release
    invalidate_gravity_release(robot, rt.right_wall.signature, 40, "safety_aborted")
    assert client.post(base + "/acceptance", json=payload2).status_code == 409
    assert not gravity_release(robot, rt.right_wall.signature, {"num_poses": 40})[0]


def test_reset_fault_epoch_still_invalidates_all_gravity_presets(station):
    from rebot_contracts.gravity_commissioning import gravity_release, save_gravity_release

    ctx, rt, _, record = station
    rt.commission_right_wall(record)
    robot = ctx.profile.primary_robot()
    evidence = dict(step_count=100, min_clearance_m=.12, min_prediction_m=.07, max_velocity_rad_s=.3,
                    hover_count=3, max_hover_sag_deg=1., max_hover_drop_mm=4., max_hover_rise_mm=3.)
    for n in (20, 40, 80):
        save_gravity_release(robot, rt.right_wall.signature, n, "a" * 64,
                             field_verified=True, field_evidence=evidence)
    ctx.engine._graph = ctx.skill_loader.load_workflow("auto_gravity_friction_calib")
    ctx.engine._graph.execution_mode = ExecutionMode.REAL_AUTO
    epoch = rt._safety_fault_epoch
    rt._safety_fault_epoch += 1  # A fault was cleared before the next graph poll.
    ctx.engine._invalidate_gravity_on_fault(epoch)
    assert all(not gravity_release(robot, rt.right_wall.signature, {"num_poses": n})[0] for n in (20, 40, 80))


def test_real_estop_reset_requires_stable_feedback_without_clearing_bus(station, monkeypatch):
    import time

    _, rt, _, _ = station
    q = np.asarray(rt.robot_cfg.home_joints_rad, float)
    feedback = SimpleNamespace(q_act=q, dq_act=np.zeros(6), tau_act=np.zeros(6),
                               gripper_deg=180., can_ok=True)
    rt.backend.read_feedback.return_value = feedback
    rt._estop_latched = True
    rt._estop_source = "right_wall:gripper_end"
    rt._reset_feedback_window.clear()
    with pytest.raises(RuntimeError, match="200 ms"):
        rt.clear_estop()
    now = time.monotonic()
    positions = np.r_[q, np.deg2rad(feedback.gripper_deg)]
    rt._reset_feedback_window.extend([(now - .25, positions.copy()), (now, positions.copy())])
    monkeypatch.setattr(rt.right_wall, "predict", lambda *args: (.15, "link5", .12, "gripper_end"))
    monkeypatch.setattr(rt, "get_safety_status", lambda: SimpleNamespace(estop_latched=rt._estop_latched))
    assert not rt.clear_estop().estop_latched
    rt.backend.clear_faults.assert_not_called()
    assert np.allclose(rt._q_cmd, q)


def test_reset_window_does_not_count_repeated_passive_sample(station):
    from rebot_rt_daemon.backends.base import BackendFeedback

    _, rt, _, _ = station
    q = np.asarray(rt.robot_cfg.home_joints_rad, float)
    rt.backend.read_feedback.return_value = BackendFeedback(
        q_act=q, dq_act=np.zeros(6), tau_act=np.zeros(6), t_mos_c=np.full(7, 25.),
        gripper_deg=180., can_ok=True)
    rt.trigger_estop("test_reset")
    rt.backend.feedback_sample_time = time.monotonic()
    rt._control_step(.005)
    time.sleep(.22)
    for _ in range(3):
        rt._control_step(.005)
    assert len(rt._reset_feedback_window) == 1
    with pytest.raises(RuntimeError, match="200 ms"):
        rt.clear_estop()
    rt.backend.feedback_sample_time = time.monotonic()
    rt._control_step(.005)
    assert rt._reset_feedback_window[-1][0] - rt._reset_feedback_window[0][0] >= .20


def test_calibration_guard_rejects_feedback_spikes_and_tracking_error(station, monkeypatch):
    from rebot_contracts import ControlMode

    _, rt, _, record = station
    rt.commission_right_wall(record)
    rt._motion_scope = MotionSafetyScope.CALIBRATION
    rt._mode = ControlMode.TRAJ_TRACK
    rt._lease.holder = "auto_gravity_sysid"
    q = np.asarray(rt.robot_cfg.home_joints_rad, float)
    fb = SimpleNamespace(q_act=q.copy(), dq_act=np.zeros(6), can_ok=True)
    monkeypatch.setattr(rt.right_wall, "predict", lambda *args: (.15, "link5", .10, "link5"))
    assert rt._observe_wall(fb, q, np.zeros(6), .005) == ""
    fb.dq_act[1] = .55
    assert rt._observe_wall(fb, q, np.zeros(6), .005) == ""
    fb.dq_act[1] = 1.6
    assert rt._observe_wall(fb, q, np.zeros(6), .005) == "calibration_velocity_spike"
    fb.dq_act[1] = 0
    assert rt._observe_wall(fb, q + .15, np.zeros(6), .005) == ""
    assert rt._observe_wall(fb, q + .35, np.zeros(6), .005) == "calibration_tracking_error"
    rt.backend.enabled = True
    fb.can_ok = False
    assert "CAN" in rt._observe_wall(fb, q, np.zeros(6), .005)
    monkeypatch.setattr(rt.right_wall, "predict", lambda *args: (.15, "link5", .03, "gripper_end"))
    assert rt._observe_wall(fb, q, np.zeros(6), .005) == "right_wall:gripper_end"
    rt.backend.enabled = False


def test_calibration_observe_wall_allows_stick_slip_but_trips_wall_and_runaway(station, monkeypatch):
    from rebot_contracts import ControlMode

    _, rt, _, record = station
    rt.commission_right_wall(record)
    rt._motion_scope = MotionSafetyScope.CALIBRATION
    rt._mode = ControlMode.TRAJ_TRACK
    rt._lease.holder = "auto_gravity_sysid"
    rt.gain_sched.set_targets(np.array([50., 50., 50., 25., 20., 15.]), np.full(6, 2.), np.full(6, 2.))
    q = np.asarray(rt.robot_cfg.home_joints_rad, float)
    fb = SimpleNamespace(q_act=q.copy(), dq_act=np.zeros(6), can_ok=True)
    monkeypatch.setattr(rt.right_wall, "predict", lambda *args: (.24, "base_link", .22, "base_link"))
    monkeypatch.setattr(rt, "_has_motion_window", lambda: True)

    # Low-Kp wrist stick-slip (0.55 rad/s, 0.15 rad lag) in open space must NOT false-trip E-Stop.
    fb.dq_act[3] = .55
    assert rt._observe_wall(fb, q + .15, np.zeros(6), .005) == ""
    fb.dq_act[3] = 0.0
    assert rt._observe_wall(fb, q + .35, np.zeros(6), .005) == "calibration_tracking_error"

    # Runaway velocity (1.30 rad/s) debounces once, trips on 2nd consecutive tick.
    fb.dq_act[1] = 1.30
    assert rt._observe_wall(fb, q, np.zeros(6), .005) == ""
    assert rt._observe_wall(fb, q, np.zeros(6), .005) == "calibration_velocity_spike"

    # Severe runaway (>1.50 rad/s) trips immediately on tick 1.
    rt._calib_vel_spike_ticks = 0
    fb.dq_act[1] = 1.60
    assert rt._observe_wall(fb, q, np.zeros(6), .005) == "calibration_velocity_spike"

    # Right-wall stop prediction remains immediate even under low-Kp.
    rt._calib_vel_spike_ticks = 0
    fb.dq_act[1] = 0.0
    monkeypatch.setattr(rt.right_wall, "predict", lambda *args: (.15, "link5", .03, "gripper_end"))
    assert rt._observe_wall(fb, q + .05, np.zeros(6), .005) == "right_wall:gripper_end"


@pytest.mark.parametrize("failure", ["write", "unavailable"])
def test_calibration_can_failure_latches_without_homing(tmp_path, monkeypatch, failure):
    from rebot_contracts import ControlMode, load_profile

    profile = load_profile(get_hub_root() / "configs/profiles/b601_rs_workstation.yaml")
    rt = ReBotRTDaemon(profile, backend_override="mock", socket_path=tmp_path / "can.sock",
                       enable_keyboard_evdev=False)
    rt.backend.connect()
    try:
        rt.enable_motors()
        rt.acquire_lease("auto_gravity_sysid", ControlMode.TRAJ_TRACK)
        home = Mock(side_effect=AssertionError("must not home after a CAN fault"))
        monkeypatch.setattr(rt, "request_safe_home", home)
        monkeypatch.setattr(rt.can_monitor, "record_failure", lambda: True)
        if failure == "write":
            monkeypatch.setattr(rt.backend, "send_mit", lambda *a, **k: False)
        else:
            rt._can_error = "CAN disconnected"
        rt._control_step(.005)
        assert rt._estop_latched and not rt._lease.lease_id
        assert rt._estop_source == f"calibration_can_{'write_failed' if failure == 'write' else 'unavailable'}"
        home.assert_not_called()
    finally:
        rt.backend.disable(force=True)
        rt.stop()


def test_calibration_lease_cannot_be_replaced_by_same_holder(tmp_path):
    from rebot_contracts import ControlMode, load_profile

    profile = load_profile(get_hub_root() / "configs/profiles/b601_rs_workstation.yaml")
    rt = ReBotRTDaemon(profile, backend_override="mock", socket_path=tmp_path / "lease.sock",
                       enable_keyboard_evdev=False)
    rt.backend.connect()
    try:
        rt.enable_motors()
        lease = rt.acquire_lease("auto_gravity_sysid", ControlMode.TRAJ_TRACK)
        with pytest.raises(RuntimeError, match="标定运动租约"):
            rt.acquire_lease("auto_gravity_sysid", ControlMode.TRAJ_TRACK)
        assert rt._lease.lease_id == lease.lease_id
        epoch = rt._safety_fault_epoch
        rt.release_lease(lease.lease_id)
        rt._safety_fault_epoch += 1
        with pytest.raises(RuntimeError, match="禁止续跑"):
            rt.acquire_lease("auto_gravity_sysid", ControlMode.TRAJ_TRACK, expected_safety_epoch=epoch)
        result = rt.start_gravity_trim_probe(profile.primary_robot().home_joints_rad, expected_safety_epoch=epoch)
        assert result["error"] == "safety_epoch_changed"
    finally:
        rt.backend.disable(force=True)
        rt.stop()


def test_real_calibration_safe_home_and_disable_succeed_when_clear(station):
    from rebot_contracts import ControlMode
    from rebot_rt_daemon.backends.base import BackendFeedback

    _, rt, _, record = station
    rt.commission_right_wall(record)
    q = np.array([0.003, 0.644, 0.672, 0.155, 0.060, 0.006], float)
    rt.backend.read_feedback.return_value = BackendFeedback(
        q_act=q, dq_act=np.zeros(6), tau_act=np.zeros(6), t_mos_c=np.full(7, 25.),
        gripper_deg=180., can_ok=True)
    rt.backend.enabled = True
    rt._begin_scope(MotionSafetyScope.CALIBRATION)
    rt._set_scope(MotionSafetyScope.NORMAL)
    assert not rt._calibration_home_inhibit
    rt.request_safe_home(disable_on_done=False)
    assert rt._mode == ControlMode.SAFE_HOMING
    assert rt._home_disable_on_done is False
    assert np.allclose(rt._home_segments[-1][1], np.zeros(6))
    rt.disable_motors()
    assert rt._mode == ControlMode.SAFE_HOMING
    assert rt._home_disable_on_done is True
    # When E-Stop is latched while elevated, viscous disable confirmation is still required.
    rt._estop_latched = True
    with pytest.raises(RuntimeError, match="viscous_disable_confirm_required"):
        rt.disable_motors()
    rt.backend.disable.side_effect = lambda **kwargs: setattr(rt.backend, "enabled", False)
    rt.disable_motors(confirm_viscous_disable=True)
    rt.backend.disable.assert_called_once_with(force=False)


def test_safe_home_routes_via_safe_waypoint_when_direct_path_near_wall(station, monkeypatch):
    from rebot_contracts import ControlMode
    from rebot_rt_daemon.backends.base import BackendFeedback

    _, rt, _, record = station
    rt.commission_right_wall(record)
    q = np.array([-0.80, 0.58, 0.68, 0.15, 0.0, 0.0], float)
    q_zero = np.zeros(6)
    rt.backend.read_feedback.return_value = BackendFeedback(
        q_act=q, dq_act=np.zeros(6), tau_act=np.zeros(6), t_mos_c=np.full(7, 25.),
        gripper_deg=0., can_ok=True)
    rt.backend.enabled = True

    def fake_seg_safe(a, b, margin=None):
        a = np.asarray(a, float)
        b = np.asarray(b, float)
        # Direct q -> zero fails, while retreat via q_j1_zero passes.
        if np.allclose(a, q) and np.allclose(b, q_zero):
            return False
        return True

    monkeypatch.setattr(rt.right_wall, "segment_safe", fake_seg_safe)
    rt.request_safe_home(disable_on_done=True)
    assert rt._mode == ControlMode.SAFE_HOMING
    assert len(rt._home_segments) == 2
    assert np.allclose(rt._home_segments[-1][1], q_zero)


def test_stop_falls_back_to_viscous_disable_if_safe_home_blocked(station, monkeypatch):
    from rebot_rt_daemon.backends.base import BackendFeedback

    _, rt, _, record = station
    rt.commission_right_wall(record)
    q = np.array([0.0, 0.60, 0.70, 0.10, 0.0, 0.0], float)
    rt.backend.read_feedback.return_value = BackendFeedback(
        q_act=q, dq_act=np.zeros(6), tau_act=np.zeros(6), t_mos_c=np.full(7, 25.),
        gripper_deg=0., can_ok=True)
    rt.backend.enabled = True
    monkeypatch.setattr(rt, "request_safe_home", Mock(side_effect=RuntimeError("blocked")))
    rt.backend.disable.side_effect = lambda **kwargs: setattr(rt.backend, "enabled", False)
    rt.stop()
    rt.backend.disable.assert_called_once()


def test_gravity_stale_allows_low_speed_jog_blocks_free_teach(station):
    from rebot_contracts import ControlMode
    from rebot_rt_daemon.backends.base import BackendFeedback

    _, rt, _, record = station
    rt.commission_right_wall(record)
    rt.robot_cfg.calibration_status.gravity_stale = True
    q = np.asarray(rt.robot_cfg.home_joints_rad, float)
    rt.backend.read_feedback.return_value = BackendFeedback(
        q_act=q, dq_act=np.zeros(6), tau_act=np.zeros(6), t_mos_c=np.full(7, 25.),
        gripper_deg=180., can_ok=True)
    rt.backend.enabled = True
    for holder in ("teleop_jog", "move_ready", "teleop_ready"):
        lease = rt.acquire_lease(holder, ControlMode.TRAJ_TRACK)
        assert rt._motion_scope == MotionSafetyScope.CALIBRATION
        rt.release_lease(lease.lease_id)
    with pytest.raises(RuntimeError, match="重力补偿待复核"):
        rt.acquire_lease("free_teach_panel", ControlMode.FREE_TEACH)
    with pytest.raises(RuntimeError, match="重力补偿待复核"):
        rt.acquire_lease("teleop_hw", ControlMode.TELEOP_STREAM)
    with pytest.raises(RuntimeError, match="重力补偿待复核"):
        rt.acquire_lease("cartesian_imp", ControlMode.CARTESIAN_IMPEDANCE)


def test_move_ready_before_standalone_hover_plans_legs_without_prepared_gravity_plan(station):
    from rebot_teleop_plugins.jog_controller import teleop_move_ready

    ctx, rt, _, record = station
    home = list(ctx.profile.primary_robot().home_joints_rad)
    pose3 = [0.12, 0.465, 1.35, -0.465, 0.45, 0.0]
    folded = [-0.0123, 0.0004, -0.0008, -0.0084, -0.0146, -0.0617]
    deep_bad = [0.0, 0.0, -0.10, 0.0, 0.0, 0.0]

    sample = JointState(q_act_rad=pose3, motors_enabled=True, gripper_deg=193.)
    send = Mock(return_value={"ok": True})
    bridge = SimpleNamespace(
        backend_name="real",
        read_joint_state=lambda: sample,
        get_safety_status=lambda: SafetyStatus(motors_enabled=True, safety_fault_epoch=7),
        stream_joint_trajectory=send,
    )
    plugin = SimpleNamespace(
        profile=ctx.profile,
        execution_mode=ExecutionMode.REAL_AUTO,
        bridge=bridge,
        calibration_ready=True,
        prepared_gravity_plan=None,
        cancel_event=None,
        vision_config_store=None,
    )

    token = task_scope.set(MotionSafetyScope.CALIBRATION)
    try:
        # 1. Before commissioning right wall -> rejected with right_wall
        out_unverified = teleop_move_ready(plugin, {"max_speed_rad_s": 0.3})
        assert not out_unverified.ok
        assert out_unverified.error == "right_wall"
        send.assert_not_called()

        # 2. After commissioning right wall
        rt.commission_right_wall(record)

        # Pose 3 (end of Stage-1 hover) -> 1 leg straight to home
        send.reset_mock()
        sample = JointState(q_act_rad=pose3, motors_enabled=True, gripper_deg=193.)
        out_pose3 = teleop_move_ready(plugin, {"max_speed_rad_s": 0.3})
        assert out_pose3.ok, out_pose3.summary
        assert send.call_count == 1
        kw3 = send.call_args.kwargs
        assert kw3["holder"] == "auto_gravity_sysid"
        assert kw3["validate_stop_preview"] is True
        assert kw3["send_vel_ff"] is True
        assert kw3["check_gripper_arrival"] is False
        assert kw3["expected_safety_epoch"] == 7
        assert np.allclose(send.call_args.args[0][-1], home, atol=1e-4)

        # Folded zero-stop -> 2 legs via safe center waypoint -> home
        send.reset_mock()
        sample = JointState(q_act_rad=folded, motors_enabled=True, gripper_deg=193.)
        out_folded = teleop_move_ready(plugin, {"max_speed_rad_s": 0.3})
        assert out_folded.ok, out_folded.summary
        assert send.call_count == 2
        for call in send.call_args_list:
            assert call.kwargs["holder"] == "auto_gravity_sysid"
            assert call.kwargs["validate_stop_preview"] is True
            assert call.kwargs["send_vel_ff"] is True
            assert call.kwargs["check_gripper_arrival"] is False
        assert np.allclose(send.call_args_list[-1].args[0][-1], home, atol=1e-4)

        # Deep out-of-limit collision -> strictly rejected
        send.reset_mock()
        sample = JointState(q_act_rad=deep_bad, motors_enabled=True, gripper_deg=193.)
        out_bad = teleop_move_ready(plugin, {"max_speed_rad_s": 0.3})
        assert not out_bad.ok
        assert out_bad.error.startswith("unsafe_calibration_ready:")
        send.assert_not_called()
    finally:
        task_scope.reset(token)


def test_calibration_runtime_snapshot_captures_live_targets(station):
    ctx, rt, _, _ = station
    rt.set_mit_gains([50., 51., 52., 25., 20., 15.], [5., 5., 5., 1., .8, .5],
                     [6., 6., 6., 1., .8, .5])
    snapshot = ctx.bridge.get_calibration_runtime()
    assert snapshot["ok"] and snapshot["kp"][:3] == [50., 51., 52.]
    assert snapshot["kd_far"][:3] == [6., 6., 6.]
    assert snapshot["gravity"]["gravity_ff_scale"] == rt.robot_cfg.mit_v15.gravity_ff_scale


def test_latched_wall_and_secondary_can_jump_recovery(station):
    from rebot_rt_daemon.backends.base import BackendFeedback

    ctx, rt, client, record = station
    rt.commission_right_wall(record)
    q = np.asarray(rt.robot_cfg.home_joints_rad, float)
    fb = BackendFeedback(q, np.zeros(6), np.zeros(6), np.full(7, 25.), gripper_deg=180.)
    rt.backend.enabled = True
    rt.backend.read_feedback.return_value = fb
    rt._begin_scope(MotionSafetyScope.CALIBRATION)
    rt._wall_fault_details = {"predicted_clearance_m": .031}
    rt.trigger_estop("right_wall:attach_wrist_camera")
    fb.can_ok = False
    fb.extra.update(jump_ids=[4], raw_positions_rad=[0.] * 7)
    rt._control_step(.005)
    status = rt.get_safety_status()
    assert status.estop_source == "right_wall:attach_wrist_camera"
    assert status.right_guard_details["predicted_clearance_m"] == .031
    assert status.feedback_jump_ids == [4] and "CAN 反馈跳变" in status.secondary_faults
    assert not status.reset_ready and not status.feedback_trusted and not status.m6_fault_latched
    send = rt.backend.send_mit.call_args
    np.testing.assert_allclose(send.args[0], q)
    assert not send.args[1].any() and not send.args[2].any()
    assert send.kwargs["gripper_mit"][2] == 0.
    # Even replacing the feedback with seven fresh replies cannot clear a jump.
    fb.can_ok = True
    fb.extra.clear()
    now = time.monotonic()
    pose = np.r_[q, np.pi]
    rt._reset_feedback_window.extend([(now - .25, pose), (now, pose)])
    with pytest.raises(RuntimeError, match="现场核实"):
        rt.clear_estop()
    assert not rt.get_safety_status().reset_checks["跳变后独立位置复核"]
    # Both RPC branches (rejected request and returned latch) report the same diagnosis.
    for action in (Mock(side_effect=RuntimeError("Cannot safe-home while E-Stop is latched")),
                   Mock(return_value=rt.get_safety_status())):
        ctx.bridge.safe_home = action
        response = client.post("/api/robot/safe_home")
        assert response.status_code == 409
        msg = response.json()["detail"]
        assert "31.0 mm" in msg and "CAN 反馈跳变" in msg and "手动复位" in msg
    rt.backend.disable.assert_not_called()


def test_home_rechecks_stop_distance_from_incident_pose(station):
    import gzip
    from rebot_rt_daemon.backends.base import BackendFeedback

    _, rt, _, record = station
    rt.commission_right_wall(record | dict(margin_m=.040, latency_s=.050, min_decel_rad_s2=2.8))
    with gzip.open(get_hub_root() / "tests/fixtures/stage2_feedback_20261221.json.gz") as stream:
        q = np.array(json.load(stream)["samples"][0]["actual"])
    rt.backend.enabled = True
    rt.backend.read_feedback.return_value = BackendFeedback(q, np.zeros(6), np.zeros(6), np.full(7, 25.))
    assert not rt._home_leg_ok(q, np.zeros(6), .4)
    st = rt.request_safe_home(disable_on_done=False)
    assert st.home_status == "running" and not rt._home_disable_on_done
    for a, b, duration in rt._home_segments:
        speed = 1.5 * np.max(np.abs(a - b)) / duration
        assert speed <= .10 + 1e-9 and rt._home_leg_ok(a, b, speed)


def test_save_gripper_range_atomic_on_real_enabled_and_confirm_current_preserves_wall(station, monkeypatch):
    ctx, rt, client, record = station
    monkeypatch.setattr(ctx, "persist_profile", lambda: True)
    robot = ctx.profile.primary_robot()
    orig_closed = float(robot.end_effector.closed_deg)
    orig_open = float(robot.end_effector.open_deg)
    orig_sig = rt.right_wall.signature

    # Commission initial right wall while disabled
    assert client.post(URL, json=record).status_code == 200
    assert ctx.bridge.get_safety_status().right_wall_verified is True

    # 1. Motors enabled: changing gripper range must return 409 and NOT mutate profile or signature
    rt.backend.enabled = True
    robot.calibration_status.gripper_stale = True
    r_reject = client.post("/api/calib/gripper/save", json={"closed_deg": 0.18, "open_deg": 287.5})
    assert r_reject.status_code == 409, r_reject.text
    assert "失能" in r_reject.json()["detail"]
    assert float(robot.end_effector.closed_deg) == pytest.approx(orig_closed)
    assert float(robot.end_effector.open_deg) == pytest.approx(orig_open)
    assert rt.right_wall.signature == orig_sig
    assert ctx.bridge.get_safety_status().right_wall_verified is True
    assert ctx._get_cached_right_wall(robot).accepted is True

    # 2. Motors enabled + confirm_current=True: clears gripper_stale while preserving signature & right_wall_verified
    r_confirm = client.post("/api/calib/gripper/save", json={"confirm_current": True})
    assert r_confirm.status_code == 200, r_confirm.text
    body_c = r_confirm.json()
    assert body_c["ok"] is True and body_c["changed"] is False
    assert body_c["right_wall_verified"] is True
    assert robot.calibration_status.gripper_stale is False
    assert rt.right_wall.signature == orig_sig
    assert ctx.bridge.get_safety_status().right_wall_verified is True

    # 3. Motors disabled + genuinely new range: rebuilds RightWall cleanly so re-commissioning works immediately
    rt.backend.enabled = False
    r_new = client.post("/api/calib/gripper/save", json={"closed_deg": 1.0, "open_deg": 280.0})
    assert r_new.status_code == 200, r_new.text
    body_n = r_new.json()
    assert body_n["ok"] is True and body_n["changed"] is True
    assert body_n["right_wall_verified"] is False
    assert rt.right_wall.asset_pair_ok is True
    assert rt.right_wall.accepted is False
    assert rt.right_wall.signature != orig_sig
    assert ctx._get_cached_right_wall(robot).signature == rt.right_wall.signature

    # Submitting acceptance for the new signature succeeds immediately without restarting RT
    r_reaccept = client.post(URL, json=record | {"signature": rt.right_wall.signature})
    assert r_reaccept.status_code == 200, r_reaccept.text
    assert ctx.bridge.get_safety_status().right_wall_verified is True


def test_visual_grasp_preflight_blocks_unverified_right_wall_cleanly(station):
    ctx, rt, _, _ = station
    sess = ctx.get_vision_grasp_session()
    assert sess["right_wall_verified"] is False
    assert sess["right_wall_reason"]

    card = ctx.agent.tool_registry._build_visual_grasp_card(sess)
    assert "open_wall_acceptance" in card.actions
    assert any(f["name"] == "右侧边界门禁" for f in card.fields)

    res_obs = ctx.vision_grasp_move_observe_and_detect(execution_mode=ExecutionMode.REAL_AUTO)
    assert res_obs["ok"] is False
    assert res_obs["error"] == "right_wall_unverified"
    assert "右侧 340 mm" in res_obs["summary"]
    assert "夹爪控制失败" not in res_obs["summary"]

    res_exec = ctx.vision_grasp_execute({"target": "cup"}, execution_mode=ExecutionMode.REAL_AUTO)
    assert res_exec["ok"] is False
    assert res_exec["error"] == "right_wall_unverified"
    assert "右侧 340 mm" in res_exec["summary"]
    assert "夹爪控制失败" not in res_exec["summary"]
