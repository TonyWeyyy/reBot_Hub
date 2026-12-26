"""Offline workstation safety and intent evaluation. Does not start the RT daemon."""
import asyncio
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace as NS
from unittest.mock import Mock

import numpy as np
import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient
from rebot_agent.orchestrator import ReBotAgentOrchestrator, _extract_target_and_dest
from rebot_agent.scene_intent import resolve
from rebot_agent.skill_loader import SkillLoader
from rebot_contracts import (DetectedObject, ExecutionMode, HybridTaskGraphSpec, TaskNodeSpec,
                             SafetyStatus, get_hub_root, load_profile)
from rebot_contracts.intent import emergency, non_action, approves
from rebot_core import BeliefStore, HybridTaskGraphEngine, PluginRegistry, PluginResult
from rebot_core.dynamic_cbf.perception.se3_ekf import SE3EKF
from rebot_gateway.motion import MotionBroker
from rebot_gateway.telemetry import SharedTelemetry
from rebot_voice.safety_reflex import SafetyKeywordInterceptor
from rebot_voice.models import VoiceSafetyAction, VoiceSource, VoiceUtterance
from rebot_voice.service import ReBotVoiceService

PROFILE = get_hub_root() / "configs/profiles/b601_rs_workstation.yaml"


@pytest.mark.parametrize("action", ["回零", "批准", "批准执行", "继续执行", "抓取", "恢复任务", "使能电机", "回放"])
@pytest.mark.parametrize("prefix", ["不要", "请不要", "不用", "不能", "先别", "禁止", "如何", "为什么", "怎么", "是否"])
def test_zh_non_action(prefix, action):
    phrase = prefix + action
    assert non_action(phrase) and not approves(phrase)
    assert SafetyKeywordInterceptor().match(phrase) is None


@pytest.mark.parametrize("action", ["approve", "confirm run", "go home", "resume", "enable motors", "pick cup", "replay", "safe home"])
@pytest.mark.parametrize("prefix", ["do not", "don't", "never", "should I", "would you", "could I", "why", "how to", "did I", "can I"])
def test_en_non_action(prefix, action):
    phrase = prefix + " " + action
    assert non_action(phrase) and not approves(phrase)
    assert SafetyKeywordInterceptor().match(phrase) is None


@pytest.mark.parametrize("text", ["我不批准", "我没批准", "我没有批准执行", "先不执行吧", "不批准", "批准吗", "approve?",
                                  "disapprove", "unapproved", "if I approve", "don't approve", "批准然后回零"])
def test_ambiguous_decision_does_not_reach_actuators(text):
    agent = Mock(backend_name="real")
    agent.bridge.backend_name = "real"
    result = ReBotAgentOrchestrator._route(agent, text, ExecutionMode.REAL_AUTO, None, "test", None, {})
    assert result.reflex_action == "non_action"
    agent.approve_and_run.assert_not_called()
    agent.bridge.safe_home.assert_not_called()


@pytest.mark.parametrize("prefix", ["", "请", "立刻", "停止后", "故障，", "M6 fault ", "stop! ", "watchdog ", "相机断连，"])
@pytest.mark.parametrize("stop", ["急停", "紧急停止", "emergency stop", "e-stop"])
def test_stop_priority(prefix, stop):
    assert emergency(prefix + stop)
    assert SafetyKeywordInterceptor().match(prefix + stop).action == VoiceSafetyAction.ESTOP


@pytest.mark.parametrize("text", ["复位急停", "解除急停", "急停复位", "reset estop", "clear estop", "reset emergency stop"])
def test_reset_is_local_only(text):
    assert SafetyKeywordInterceptor().match(text) is None
    agent = Mock()
    agent.bridge.backend_name = "real"
    r = ReBotAgentOrchestrator._route(agent, text, ExecutionMode.REAL_AUTO, None, "test", None, {})
    agent.propose_motion.assert_called_once_with("robot/clear_estop", "test")
    assert r.reflex_action == "local_confirmation_required"
    assert emergency(text + "，急停")


@pytest.mark.parametrize("template", ["把 {} 放进 tray", "pick {} and put into tray", "把{}放到托盘", "place {} in tray"])
@pytest.mark.parametrize("query", ["cup", "杯子", "#10", "red cup", "红杯子", "red"])
def test_subject_and_full_id(template, query):
    belief = NS(detected_objects=[DetectedObject(obj_id=1, label="tray"),
                                  DetectedObject(obj_id=10, label="cup", color_tag="red")])
    assert _extract_target_and_dest(template.format(query), belief) == ("cup", "tray")
    assert resolve("抓 #100", belief)[3]
    belief.detected_objects.append(DetectedObject(obj_id=12, label="cup", bbox_xyxy=(10, 10, 20, 20)))
    assert resolve("pick cup", belief)[3]
    assert resolve("pick right cup", belief)[2][0].obj_id == 12


@pytest.fixture
def stack():
    registry = PluginRegistry()
    registry.discover_builtin_plugins()
    belief = BeliefStore()
    bridge = Mock(backend_name="mock", mock_sensors=True)
    profile = load_profile(PROFILE)
    engine = HybridTaskGraphEngine(registry, bridge, belief, profile, Mock(), skill_loader=SkillLoader())
    return NS(bridge=bridge, engine=engine, belief=belief, profile=profile, registry=registry,
              agent=NS(pending_graphs={}))


def test_builtin_contracts(stack):
    loader = stack.engine.skill_loader
    skills = loader.list_skills()
    manifests = stack.registry.list_manifests()
    assert len(skills) >= 26 and len(manifests) >= 38
    for manifest in manifests:
        assert manifest.id and manifest.version and callable(stack.registry.get(manifest.id).execute)
        assert manifest.model_validate_json(manifest.model_dump_json()) == manifest
    for skill in skills:
        graph = loader.load_workflow(skill.name)
        if skill.name == "teach_path_replay":
            assert not stack.engine.validate_graph(graph)["ok"]
            graph.nodes[-1].params["path_name"] = "offline"
        result = stack.engine.validate_graph(graph)
        assert result["ok"], (skill.name, result["errors"])


def graph():
    return HybridTaskGraphSpec(graph_id="approved", nodes=[
        TaskNodeSpec(id="one", kind="action", plugin="calibration.doctor")])


def test_graph_lifetime(stack):
    engine = stack.engine
    g = graph()
    with pytest.raises(ValueError):
        engine.start_async(HybridTaskGraphSpec(graph_id="empty"))
    with pytest.raises(ValueError):
        engine.start_async(g, start_node_id="missing")
    g.nodes[0].next = "missing"
    with pytest.raises(ValueError):
        engine.start_async(g)
    g.nodes[0].next = None
    entered, finish = threading.Event(), threading.Event()
    def work(*args):
        entered.set()
        assert finish.wait(2)
        return PluginResult(ok=True, summary="done")
    stack.registry.execute_plugin = work
    run_id = engine.start_async(g)
    assert entered.wait(1)
    assert engine.pause()["pause_requested"]
    assert engine.snapshot()["status"] == "running"
    with pytest.raises(ValueError):
        engine.start_async(g)
    finish.set()
    for _ in range(100):
        if engine.snapshot()["status"] == "paused":
            break
        time.sleep(.005)
    assert engine.snapshot()["status"] == "paused"
    engine.cancel()
    engine._worker_thread.join(1)
    assert engine.snapshot()["status"] == "cancelled"
    assert engine.start_async(g) != run_id
    engine._worker_thread.join(1)
    assert engine.snapshot()["status"] == "succeeded"


@pytest.mark.parametrize("mode", list(ExecutionMode))
def test_concurrent_approval(stack, mode):
    agent = ReBotAgentOrchestrator.__new__(ReBotAgentOrchestrator)
    agent._approval_lock = threading.RLock()
    agent._proposal_times = {}
    agent.pending_graphs = {"approved": graph()}
    agent.engine = Mock()
    agent.engine.start_async.return_value = "first"
    agent.memory = Mock()
    agent._ops = {}
    barrier = threading.Barrier(2)
    agent.engine.validate_start.side_effect = lambda *args: barrier.wait(1)
    def submit(_):
        try:
            return agent.approve_and_run("approved", execution_mode=mode)["ok"]
        except KeyError:
            return False
    with ThreadPoolExecutor(2) as pool:
        assert sorted(pool.map(submit, [1, 2])) == [False, True]
    agent.engine.start_async.assert_called_once()


def test_broker_bound_to_state_and_session(stack):
    status = SafetyStatus()
    stack.bridge.get_safety_status.return_value = status
    broker = MotionBroker(stack)
    path = "robot/safe_home"
    for change in ("epoch", "body", "query", "owner", "timeout"):
        key = broker.propose(path, "local", {}, "", "desk")["approval_id"]
        if change == "epoch":
            status.safety_fault_epoch += 1
        if change == "timeout":
            from dataclasses import replace
            broker.pending[key] = replace(broker.pending[key], deadline=0)
        with pytest.raises(HTTPException):
            broker.consume(key, "other" if change == "owner" else "desk", path,
                           {"bad": 1} if change == "body" else {}, "x=1" if change == "query" else "")
    key = broker.propose("palm_follow/start", "remote")["approval_id"]
    broker.consume(key, "desk", "palm_follow/start", {}, "")
    assert broker.heartbeat("desk", "palm")
    assert not broker.heartbeat("desk", "teach") and not broker.heartbeat("other")
    stack.palm_v14 = Mock()
    broker.release("desk")
    stack.palm_v14.stop.assert_called_once()
    assert not broker.heartbeat("desk")


def test_gateway_local_challenge_without_rt(tmp_path):
    from rebot_gateway import ReBotGatewayContext, create_gateway_app
    ctx = ReBotGatewayContext(PROFILE, backend="mock", embedded=True, mock_sensors=True,
                              enable_evdev=False, recordings_dir=tmp_path)
    # No daemon, no RT transport. Swap in a pure test double before exercising policy.
    ctx.bridge = Mock(backend_name="real", mock_sensors=True)
    ctx.bridge.get_safety_status.return_value = SafetyStatus()
    ctx.bridge.enable_motors.return_value = SafetyStatus(motors_enabled=True)
    app = create_gateway_app(ctx)
    url = f"http://127.0.0.1:{ctx.port}"
    client = TestClient(app, base_url=url, client=("127.0.0.1", 1101),
                        headers={"Origin": url, "X-ReBot-Client":"desktop","X-ReBot-Session":"desk"})
    path = "/api/robot/enable"
    remote = client.post(path, headers={"X-ReBot-Simulate-Remote":"1"})
    assert remote.status_code == 428
    key = remote.json()["detail"]["proposal"]["approval_id"]
    assert client.get("/api/motion/inbox").json()["items"][0]["approval_id"] == key
    assert client.post(path, headers={"X-ReBot-Approval":key,"X-ReBot-Simulate-Remote":"1"}).status_code == 403
    ctx.bridge.enable_motors.assert_not_called()
    assert client.post(path, headers={"X-ReBot-Approval":key}).status_code == 200
    assert client.post(path, headers={"X-ReBot-Approval":key}).status_code == 409
    ctx.bridge.enable_motors.assert_called_once()


def test_voice_mute_and_failure():
    bridge, engine = Mock(backend_name="mock"), Mock()
    voice = ReBotVoiceService(bridge=bridge, engine=engine, agent=Mock())
    voice.tts = Mock()
    voice.tts.speak.return_value = ""
    voice.enabled = False
    home = VoiceUtterance(source=VoiceSource.MOBILE_MIC, text="回零")
    assert not voice.process_utterance(home, execution_mode=ExecutionMode.REAL_DRY_RUN).ok
    bridge.safe_home.assert_not_called()
    assert voice.process_utterance(home.model_copy(update={"text":"急停"})).ok
    bridge.trigger_estop.assert_called_once()
    voice.enabled = True
    bridge.safe_home.side_effect = RuntimeError("failed")
    assert not voice.process_utterance(home).ok


def test_ekf_rejects_reordered_and_large_updates():
    ekf = SE3EKF()
    pose = np.eye(4)
    for i in range(10):
        assert ekf.update(pose, i / 30)[0]
    for ts in (.2, .3, float("nan")):
        assert not ekf.update(pose, ts)[0]
    for i in range(10, 22):
        pose[0, 3] = .22 * (-1)**i
        assert not ekf.update(pose, i/30)[0]
    assert abs(ekf.get_state().p[0]) < .001


def test_shared_sampling():
    async def check():
        count = 0
        async def produce():
            nonlocal count
            count += 1
            return {"sample":count}
        source = SharedTelemetry(produce)
        assert len(set(await asyncio.gather(*(source.sample() for _ in range(8))))) == 1
        assert count == 1
    asyncio.run(check())


def test_rgbd_blackbox_preserves_frame_and_run(stack, tmp_path):
    import base64
    import zlib
    from rebot_contracts import CameraFrameMeta
    from rebot_core.mcap_recorder import MCAPBlackboxRecorder, MCAPBlackboxReplayer
    meta = CameraFrameMeta(seq=9, height=5, width=6)
    rgb = np.zeros((5, 6, 3), np.uint8)
    depth = np.arange(30, dtype=np.float32).reshape(5, 6) / 30
    depth[0, 2] = np.nan
    stack.belief.update_active_graph({"status": "running", "run_id": "r-tag"})
    rec = MCAPBlackboxRecorder(stack.belief, stack.profile, output_dir=tmp_path,
                               rgbd_getter=lambda: (rgb, depth, meta))
    path = rec.start()
    try:
        for _ in range(100):
            if rec._last_frame:
                break
            time.sleep(.01)
    finally:
        rec.stop()
    frame = MCAPBlackboxReplayer(tmp_path).get_frame_at(path.name, 30)
    assert frame["camera_meta"]["seq"] == 9
    raw = zlib.decompress(base64.b64decode(frame["camera_depth"]["depth_b64"]))
    np.testing.assert_equal(np.frombuffer(raw, "<f4").reshape(depth.shape), depth)
    for key in ("joint_state", "tactile", "camera_depth", "world_belief"):
        assert frame[key]["run_id"] == "r-tag"


def test_recycled_detection_invalidates_rehearsal(stack):
    b = stack.belief
    cup = DetectedObject(obj_id=10, label="cup", position_base_m=(.2, .1, .05))
    b.update_detections([cup])
    b.update_grasps([Mock()], target_obj_id=10, target_label="cup")
    b.set_twin_rehearsal({"ok": True})
    b.update_detections([cup.model_copy(update={"confidence": .91})])
    assert b.selected_grasp is not None
    b.update_detections([cup.model_copy(update={"position_base_m": (.42, .1, .05)})])
    assert not b.grasp_candidates and b.selected_grasp is None and b.twin_rehearsal is None


def test_graph_authorization_expires_with_station(stack):
    safety = SafetyStatus()
    stack.bridge.get_safety_status.return_value = safety
    stack.palm_v14 = Mock()
    broker = MotionBroker(stack)
    g = stack.engine.skill_loader.load_workflow("palm_vision_tracking")
    g.execution_mode = ExecutionMode.REAL_AUTO
    body = {"graph": g.model_dump(mode="json")}
    ticket = broker.propose("graph/run", "remote", body)
    assert ticket["continuous"] == "palm"
    broker.consume(ticket["approval_id"], "desk", "graph/run", body, "")
    assert broker.heartbeat("desk", "palm")
    safety.estop_latched = True
    assert not broker.heartbeat("desk", "palm")
    broker.release(expired_only=True)
    stack.palm_v14.stop.assert_called_once()
    assert broker.owner is None


@pytest.mark.parametrize("phrase", ["无需回零", "不需要回零", "等等再回零", "记录安全归位过程", "回零然后抓取", "不要再回零", "approve and go home"])
def test_only_unambiguous_home_phrase(phrase):
    assert SafetyKeywordInterceptor().match(phrase) is None


def test_no_cross_task_diagnosis():
    import json
    from rebot_contracts.diagnostics import run_diagnosis
    events = [json.dumps({"event": "pick_contact_unconfirmed", "data": {"run_id": "old"}}),
              json.dumps({"event": "watchdog_tripped", "data": {"run_id": "now", "age_ms": 206}}),
              "malformed", json.dumps({"event": "pick_object_slipped"})]
    advice, facts = run_diagnosis({"run_id": "now"}, events)
    assert len(advice) == len(facts) == 1
    assert facts[0]["metrics"]["age_ms"] == 206
    assert run_diagnosis({}, events) == ([], [])


def test_conflicting_id_and_category():
    b = NS(detected_objects=[DetectedObject(obj_id=10, label="tray", color_tag="red")])
    assert resolve("抓取 #10 蓝色杯子", b)[3]
    assert resolve("pick #10 green tray", b)[3]


def test_broker_reject_clears_graph_and_mobile_mirror(stack):
    g = graph()
    stack.agent.pending_graphs[g.graph_id] = g
    stack.agent.reject_pending_graph = lambda key: bool(stack.agent.pending_graphs.pop(key, None))
    stack.companion = Mock()
    stack.companion.snapshot.return_value = {"mirrored_card": {"fields": [{"name": "graph_id", "value": g.graph_id}]}}
    stack.bridge.get_safety_status.return_value = SafetyStatus()
    broker = MotionBroker(stack)
    body = {"graph_id": g.graph_id, "execution_mode": "REAL_AUTO"}
    item = broker.propose("agent/approve", "mobile", body)
    assert broker.reject(item["approval_id"])
    assert not stack.agent.pending_graphs and not broker.inbox()
    stack.companion.clear_mirrored_card.assert_called_once()
    with pytest.raises(HTTPException):
        broker.consume(item["approval_id"], "desk", "agent/approve", body, "")


def test_confirmed_graph_cannot_be_swapped(stack):
    from rebot_contracts.authorization import motion_approval, reviewed_plan
    g = graph()
    g.execution_mode = ExecutionMode.REAL_AUTO
    stack.bridge.backend_name = "real"
    stack.bridge.operator_required = True
    stack.bridge.plugin_camera_issue.return_value = ""
    stack.bridge.get_safety_status.return_value = SafetyStatus()
    permit = motion_approval.set("confirmed")
    plan = reviewed_plan.set(g.model_dump(mode="json"))
    try:
        g.nodes[0].params["unreviewed"] = True
        with pytest.raises(ValueError, match="确认版本"):
            stack.engine.start_async(g)
        assert not stack.engine.snapshot()["run_id"]
    finally:
        reviewed_plan.reset(plan)
        motion_approval.reset(permit)


def test_live_telemetry_includes_shared_parameters(tmp_path):
    from rebot_gateway import ReBotGatewayContext, create_gateway_app
    from rebot_contracts.control_parameters import parameters
    ctx = ReBotGatewayContext(PROFILE, backend="mock", embedded=True, mock_sensors=True,
                              enable_evdev=False, recordings_dir=tmp_path)
    with TestClient(create_gateway_app(ctx, manage_lifecycle=False)) as c:
        with c.websocket_connect("/ws/telemetry") as ws:
            status = ws.receive_json()
            assert status["backend"] == "mock"
            assert status["control_parameters"] == parameters()


def test_gate_rechecks_generation_under_lock(stack):
    from rebot_contracts.authorization import motion_approval, reviewed_gate
    engine = stack.engine
    engine._graph = graph()
    engine._graph.execution_mode = ExecutionMode.REAL_AUTO
    engine._status = "paused"
    engine._run_id = "second"
    stack.bridge.backend_name = "real"
    stack.bridge.operator_required = True
    with pytest.raises(ValueError, match="本机"):
        engine.step()
    key = motion_approval.set("approval")
    gate = reviewed_gate.set(("first", None, None))
    try:
        with pytest.raises(ValueError, match="原确认失效"):
            engine.resume()
        assert engine.snapshot()["status"] == "paused"
    finally:
        motion_approval.reset(key)
        reviewed_gate.reset(gate)


def test_unconfirmed_voice_estop_reports_failure():
    bridge, engine = Mock(), Mock()
    bridge.trigger_estop.return_value = SafetyStatus(rt_connected=False, estop_latched=True)
    voice = ReBotVoiceService(bridge=bridge, engine=engine, agent=Mock())
    voice.tts = Mock()
    voice.tts.speak.return_value = ""
    voice.enabled = False
    result = voice.process_utterance(VoiceUtterance(source=VoiceSource.MOBILE_MIC, text="急停"))
    assert not result.ok
    bridge.trigger_estop.assert_called_once()
    engine.cancel.assert_called_once()


def test_diagnostic_without_real_feedback_has_no_fake_values(stack):
    from rebot_agent.tool_registry import EmbodiedToolRegistry
    stack.bridge.backend_name = "real"
    stack.bridge.read_joint_state.return_value = None
    stack.bridge.read_tactile.return_value = None
    stack.bridge.get_safety_status.return_value = SafetyStatus(rt_connected=False)
    result = EmbodiedToolRegistry._inspect_robot_state(NS(orchestrator=stack), {}, ExecutionMode.REAL_DRY_RUN)
    assert result.data["max_mos_temp_c"] is None and result.data["motors_enabled"] is None
    assert result.data["tactile"]["total_force_adc"] is None
    assert "未知" in result.summary and "25.0°C" not in result.summary
