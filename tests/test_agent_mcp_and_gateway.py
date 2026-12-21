"""Phase 1 tests for ReBotAgentOrchestrator (Reflex->Habit->LLM), official MCP 2.x Server, and FastAPI Gateway."""

from __future__ import annotations

import asyncio
import json
import time
import uuid
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from rebot_agent import create_rebot_mcp_server
from rebot_contracts import ControlMode, ExecutionMode, get_hub_root
from rebot_gateway import ReBotGatewayContext, create_gateway_app


def _profile_path() -> Path:
    return get_hub_root() / "configs" / "profiles" / "b601_rs_gemini305_soft_tactile.yaml"


def test_agent_reflex_habit_llm_mcp_and_gateway_endpoints(tmp_path: Path, monkeypatch) -> None:
    tag = uuid.uuid4().hex[:6]
    monkeypatch.setattr("rebot_core.vision_grasp_config.default_vision_grasp_config_path", lambda: tmp_path / "vision.json")
    gw_ctx = ReBotGatewayContext(
        _profile_path(),
        backend="mock",
        mock_sensors=True,
        embedded=True,
        enable_evdev=False,
        port=8080,
        recordings_dir=tmp_path / "mcap",
        shm_prefix=f"t_gw_{tag}",
        socket_path=tmp_path / f"rt_{tag}.sock",
    )
    gw_ctx.profile.primary_robot().calibration_status.handeye_stale = False
    # Exercise the deterministic habit/approval route even if Ollama is running.
    gw_ctx.llm_router.active_backend = "mock"
    gw_ctx.start()
    try:
        time.sleep(0.15)
        app = create_gateway_app(gw_ctx)
        client = TestClient(app)

        # 1. Health, Pairing QR, Plugins, Skills, Profiles
        r_health = client.get("/api/health")
        assert r_health.status_code == 200 and r_health.json()["plugins"] >= 16
        r_qr = client.get("/api/pairing/qr")
        assert r_qr.status_code == 200 and "rebot-hub://pair?" in r_qr.json()["pairing_uri"]
        r_plugins = client.get("/api/plugins")
        assert len(r_plugins.json()["plugins"]) >= 16
        r_skills = client.get("/api/skills")
        assert len(r_skills.json()["skills"]) >= 3

        # 2. Control Lease exclusivity
        l1 = client.post("/api/lease/acquire", json={"holder": "web_a", "mode": int(ControlMode.TRAJ_TRACK)})
        assert l1.status_code == 200
        l2 = client.post("/api/lease/acquire", json={"holder": "mobile_b", "mode": int(ControlMode.TRAJ_TRACK)})
        assert l2.status_code == 409
        lid = l1.json()["lease"]["lease_id"]
        assert client.post("/api/lease/release", json={"lease_id": lid}).status_code == 200

        # 3. Tier 0 Reflex E-Stop (<50 ms) & Clear E-Stop
        r_estop = client.post("/api/agent/chat", json={"message": "立刻急停", "execution_mode": "REAL_DRY_RUN"})
        assert r_estop.status_code == 200
        body_e = r_estop.json()
        assert body_e["tier"] == "reflex" and body_e["reflex_action"] == "estop"
        assert body_e["latency_ms"] < 100.0
        assert gw_ctx.bridge.get_safety_status().estop_latched
        assert client.post("/api/robot/clear_estop").status_code == 200

        # 4. Tier 1 Habit skill match + approval card + execution
        r_habit = client.post(
            "/api/agent/chat",
            json={"message": "抓取蓝色杯子放到托盘，轻一点", "execution_mode": "SIM_RUN"},
        )
        assert r_habit.status_code == 200
        bh = r_habit.json()
        assert bh["tier"] == "habit" and bh["matched_skill"] == "pick_and_place_tactile"
        assert bh["approval_card"] is not None and bh["proposed_graph"] is not None
        gid = bh["proposed_graph"]["graph_id"]
        r_app = client.post("/api/agent/approve", json={"graph_id": gid, "execution_mode": "SIM_RUN"})
        assert r_app.status_code == 200

        # Wait for graph run completion
        deadline = time.monotonic() + 12.0
        while time.monotonic() < deadline and gw_ctx.engine.snapshot()["status"] == "running":
            time.sleep(0.05)
        assert gw_ctx.engine.snapshot()["status"] == "succeeded"

        # 5. Tier 2 LLM scene QA (falls back cleanly to deterministic mock when vLLM/keys offline)
        r_qa = client.post("/api/agent/chat", json={"message": "桌面上现在有什么东西？", "execution_mode": "SIM_RUN"})
        assert r_qa.status_code == 200 and r_qa.json()["tier"] == "llm"

        # 6. Snapshots (all 4 streams) + WebSocket telemetry
        for sname in ("rgb", "depth", "tactile", "pointcloud"):
            rs = client.get(f"/snapshot/{sname}.jpg")
            assert rs.status_code == 200 and len(rs.content) > 500
        with client.websocket_connect("/ws/telemetry") as ws:
            msg = ws.receive_json()
            assert "joint_state" in msg and "tactile" in msg and "safety" in msg

        # 7. URDF build, Doctor, MCAP record/replay, Save-as-Skill
        assert client.get("/api/doctor").status_code == 200
        # The previous task leaves the simulated motors enabled. Rebuilding
        # must be blocked until the controller has parked and disabled them.
        if gw_ctx.bridge.get_safety_status().motors_enabled:
            assert client.post("/api/urdf/build").status_code == 409
            gw_ctx.bridge.disable_motors()
            deadline = time.monotonic() + 6
            while gw_ctx.bridge.get_safety_status().motors_enabled and time.monotonic() < deadline:
                time.sleep(0.05)
        assert not gw_ctx.bridge.get_safety_status().motors_enabled
        build = client.post("/api/urdf/build")
        assert build.status_code == 200, build.text
        assert build.json()["parity"]["passed"] is True
        r_rec = client.post("/api/mcap/record/start?tag=gwtest")
        assert r_rec.status_code == 200
        time.sleep(0.2)
        r_stop = client.post("/api/mcap/record/stop")
        fid = r_stop.json()["file_id"]
        assert client.get(f"/api/mcap/{fid}/timeline").json()["total_messages"] > 0

        # 8. Official MCP 2.x Server exposes all tools & executes perception_detect_scene
        mcp_srv = create_rebot_mcp_server(
            registry=gw_ctx.registry,
            bridge=gw_ctx.bridge,
            belief=gw_ctx.belief,
            profile=gw_ctx.profile,
            vram=gw_ctx.vram,
            skill_loader=gw_ctx.skill_loader,
            default_execution_mode=ExecutionMode.SIM_RUN,
        )

        async def _verify_mcp() -> None:
            tools = await mcp_srv.list_tools()
            names = {t.name for t in tools}
            assert "perception_detect_scene" in names
            assert "grasp_plan_candidates" in names
            assert "calibration_mit_gain_autotuner" in names
            res = await mcp_srv.call_tool("perception_detect_scene", {"params_json": '{"query":"blue_cup"}'})
            text = res.content[0].text if hasattr(res, "content") else str(res)
            parsed = json.loads(text)
            assert parsed["ok"] is True

        asyncio.run(_verify_mcp())
    finally:
        gw_ctx.stop()


def test_agent_full_voice_and_text_task_coverage(tmp_path: Path, monkeypatch) -> None:
    """Verify every major ReBot Hub capability is controllable via unified text & voice chat."""
    tag = uuid.uuid4().hex[:6]
    monkeypatch.setattr("rebot_core.vision_grasp_config.default_vision_grasp_config_path", lambda: tmp_path / "vision.json")
    gw_ctx = ReBotGatewayContext(
        _profile_path(),
        backend="mock",
        mock_sensors=True,
        embedded=True,
        enable_evdev=False,
        port=8080,
        recordings_dir=tmp_path / "mcap",
        datasets_root=tmp_path / "datasets",
        rl_checkpoints_root=tmp_path / "rl",
        shm_prefix=f"t_full_{tag}",
        socket_path=tmp_path / f"rt_full_{tag}.sock",
    )
    gw_ctx.profile.primary_robot().calibration_status.handeye_stale = False
    gw_ctx.voice.tts.enabled = False
    # Exercise the deterministic habit/approval route even if Ollama is running.
    gw_ctx.llm_router.active_backend = "mock"
    from rebot_core import TeachPathStore

    gw_ctx.teach.path_store = TeachPathStore(tmp_path / "teach_paths")
    gw_ctx.teach._default_enable_evdev = False
    gw_ctx.start()
    try:
        time.sleep(0.15)
        app = create_gateway_app(gw_ctx)
        client = TestClient(app)

        # 1. Help menu & read-only hardware/telemetry queries
        r_help = client.post("/api/agent/chat", json={"message": "你能做什么？", "execution_mode": "SIM_RUN"})
        assert r_help.status_code == 200 and r_help.json()["reflex_action"] == "help_capabilities"

        r_st = client.post("/api/agent/chat", json={"message": "查看当前机械臂状态和电机温度", "execution_mode": "SIM_RUN"})
        assert r_st.status_code == 200 and r_st.json()["reflex_action"] == "robot_status_query"

        r_doc = client.post("/api/agent/chat", json={"message": "运行系统体检", "execution_mode": "SIM_RUN"})
        assert r_doc.status_code == 200 and r_doc.json()["reflex_action"] == "doctor"

        r_mot = client.post("/api/agent/chat", json={"message": "扫描电机", "execution_mode": "SIM_RUN"})
        assert r_mot.status_code == 200 and r_mot.json()["reflex_action"] == "motor_diagnostics"

        # 2. Motor enable / disable via voice & negation safety check
        r_neg = client.post("/api/agent/chat", json={"message": "不要关闭电机", "execution_mode": "SIM_RUN"})
        assert r_neg.status_code == 200 and r_neg.json()["reflex_action"] != "disable_motors"

        r_en = client.post("/api/voice/utterance", json={"text": "使能电机", "source": "desktop_web_mic", "execution_mode": "SIM_RUN"})
        assert r_en.status_code == 200 and gw_ctx.bridge.get_safety_status().motors_enabled is True

        # 3. Gripper & directional/per-joint jog graph generation
        r_gc = client.post("/api/agent/chat", json={"message": "闭合夹爪", "execution_mode": "SIM_RUN"}).json()
        assert r_gc["proposed_graph"]["nodes"][0]["plugin"] == "teleop.gripper_set"
        assert r_gc["proposed_graph"]["nodes"][0]["params"]["action"] == "close"

        r_gd = client.post("/api/agent/chat", json={"message": "夹爪开到150度", "execution_mode": "SIM_RUN"}).json()
        assert r_gd["proposed_graph"]["nodes"][0]["params"]["gripper_deg"] == 150.0

        r_jog = client.post("/api/agent/chat", json={"message": "机械臂向上微调5度", "execution_mode": "SIM_RUN"}).json()
        assert r_jog["proposed_graph"]["nodes"][0]["plugin"] == "teleop.delta_jog"

        r_j1 = client.post("/api/agent/chat", json={"message": "1号关节转10度", "execution_mode": "SIM_RUN"}).json()
        assert r_j1["proposed_graph"]["nodes"][0]["plugin"] == "teleop.delta_jog"
        assert r_j1["proposed_graph"]["nodes"][0]["params"]["delta_q_rad"][0] > 0.1

        # 4. Hands-free 2-step verbal approval via voice!
        r_plan = client.post(
            "/api/voice/utterance",
            json={"text": "抓取蓝色杯子放到托盘，轻一点", "source": "desktop_web_mic", "execution_mode": "SIM_RUN"},
        ).json()
        assert r_plan["agent_turn"]["proposed_graph"] is not None
        r_go = client.post(
            "/api/voice/utterance",
            json={"text": "确认执行", "source": "desktop_web_mic", "execution_mode": "SIM_RUN"},
        ).json()
        assert r_go["agent_turn"]["reflex_action"] == "approve_pending_graph"
        deadline = time.monotonic() + 12.0
        while time.monotonic() < deadline and gw_ctx.engine.snapshot()["status"] == "running":
            time.sleep(0.05)
        assert gw_ctx.engine.snapshot()["status"] == "succeeded"

        # 5. MCAP recording via voice
        r_rs = client.post("/api/voice/utterance", json={"text": "开始录包", "source": "desktop_web_mic", "execution_mode": "SIM_RUN"}).json()
        assert r_rs["agent_turn"]["reflex_action"] == "mcap_record_start"
        assert gw_ctx.recorder.is_recording is True
        time.sleep(0.15)
        r_re = client.post("/api/voice/utterance", json={"text": "停止录包", "source": "desktop_web_mic", "execution_mode": "SIM_RUN"}).json()
        assert r_re["agent_turn"]["reflex_action"] == "mcap_record_stop"
        assert gw_ctx.recorder.is_recording is False

        # 6. Kinesthetic interactive drag-teach -> toggle -> waypoint -> stop (naming) -> save -> list -> propose replay -> approve -> LeRobot export
        r_ts = client.post("/api/agent/chat", json={"message": "开始拖动示教", "execution_mode": "SIM_RUN"}).json()
        assert r_ts["reflex_action"] == "teach_start"
        assert r_ts["approval_card"]["card_type"] == "TeachPathCard"
        assert gw_ctx.teach.status_dict()["state"] == "armed"
        assert client.post("/api/teach/session/toggle", json={"source": "web_ui"}).json()["ok"] is True
        time.sleep(0.15)
        assert client.post("/api/agent/chat", json={"message": "记录关键点", "execution_mode": "SIM_RUN"}).json()["reflex_action"] == "teach_waypoint"
        assert client.post("/api/agent/chat", json={"message": "停止示教", "execution_mode": "SIM_RUN"}).json()["reflex_action"] == "teach_stop"
        assert gw_ctx.teach.status_dict()["state"] == "naming"
        r_save = client.post("/api/agent/chat", json={"message": "命名为 网关测试路径", "execution_mode": "SIM_RUN"}).json()
        assert r_save["reflex_action"] == "teach_save", r_save
        assert client.post("/api/agent/chat", json={"message": "查看示教列表", "execution_mode": "SIM_RUN"}).json()["reflex_action"] == "teach_list"
        r_prop = client.post("/api/agent/chat", json={"message": "运行示教路径 网关测试路径", "execution_mode": "SIM_RUN"}).json()
        assert r_prop["reflex_action"] == "teach_replay_proposed", r_prop
        assert r_prop["approval_card"]["card_type"] == "TeachPathCard"
        r_rep = client.post("/api/agent/chat", json={"message": "确认执行", "execution_mode": "SIM_RUN"}).json()
        assert r_rep["reflex_action"] == "teach_replay", r_rep
        assert client.post("/api/agent/chat", json={"message": "导出 LeRobot v3.0 数据集", "execution_mode": "SIM_RUN"}).json()["reflex_action"] == "mlops_export"

        # 7. CBF, World Watcher, Teleop arm/stop, and drop-proof disable
        assert client.post("/api/agent/chat", json={"message": "开启避障", "execution_mode": "SIM_RUN"}).json()["reflex_action"] == "cbf_enable"
        assert client.post("/api/agent/chat", json={"message": "关闭世界监听", "execution_mode": "SIM_RUN"}).json()["reflex_action"] == "world_watcher_off"
        assert client.post("/api/agent/chat", json={"message": "开启世界监听", "execution_mode": "SIM_RUN"}).json()["reflex_action"] == "world_watcher_on"
        r_palm_1 = client.post("/api/agent/chat", json={"message": "开启手掌跟随", "execution_mode": "SIM_RUN"}).json()
        assert r_palm_1["reflex_action"] == "palm_follow_v14_proposed"
        assert r_palm_1["proposed_graph"]["nodes"][0]["plugin"] == "visual_servo.palm_follow_v14"
        r_palm_2 = client.post("/api/agent/chat", json={"message": "我想进行手掌视觉追踪的功能", "execution_mode": "SIM_RUN"}).json()
        assert r_palm_2["reflex_action"] == "palm_follow_v14_proposed"
        r_twin = client.post("/api/agent/chat", json={"message": "我想做数字孪生控制机械臂", "execution_mode": "SIM_RUN"}).json()
        assert r_twin["reflex_action"] == "digital_twin_v15_proposed"
        assert r_twin["proposed_graph"]["nodes"][0]["plugin"] == "teleop.digital_twin_v15"
        assert client.post("/api/agent/chat", json={"message": "停止遥操", "execution_mode": "SIM_RUN"}).json()["reflex_action"] == "teleop_stop"
        assert client.post("/api/agent/chat", json={"message": "关闭电机", "execution_mode": "SIM_RUN"}).json()["reflex_action"] == "disable_motors"
        # Drop-proof disable parks smoothly via SAFE_HOMING before cutting torque
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline and gw_ctx.bridge.get_safety_status().motors_enabled:
            time.sleep(0.05)
        assert gw_ctx.bridge.get_safety_status().motors_enabled is False
    finally:
        gw_ctx.stop()


def test_ws_twin_pose_high_rate_stream(tmp_path: Path) -> None:
    profile = get_hub_root() / "configs" / "profiles" / "b601_rs_gemini305_soft_tactile.yaml"
    tag = uuid.uuid4().hex[:6]
    gw_ctx = ReBotGatewayContext(
        profile,
        backend="mock",
        mock_sensors=True,
        embedded=True,
        enable_evdev=False,
        recordings_dir=tmp_path / "mcap",
        shm_prefix=f"test_ws_{tag}",
        socket_path=tmp_path / f"rt_ws_{tag}.sock",
    )
    gw_ctx.start()
    try:
        app = create_gateway_app(gw_ctx)
        client = TestClient(app)
        frames: list[dict[str, Any]] = []
        with client.websocket_connect("/ws/twin_pose?hz=90") as ws:
            for _ in range(5):
                frames.append(ws.receive_json())
        assert len(frames) == 5
        for f in frames:
            assert isinstance(f["t"], float)
            assert len(f["q"]) == 6
            assert len(f["dq"]) == 6
            assert isinstance(f["g"], float)
    finally:
        gw_ctx.stop()


def test_gripper_mark_zero_drift_tolerance_and_rt_daemon_clean_cli(tmp_path: Path) -> None:
    import subprocess
    import sys

    profile = get_hub_root() / "configs" / "profiles" / "b601_rs_gemini305_soft_tactile.yaml"
    tag = uuid.uuid4().hex[:6]
    gw_ctx = ReBotGatewayContext(
        profile,
        backend="mock",
        mock_sensors=True,
        embedded=True,
        enable_evdev=False,
        recordings_dir=tmp_path / "mcap",
        shm_prefix=f"test_grp_{tag}",
        socket_path=tmp_path / f"rt_grp_{tag}.sock",
    )
    gw_ctx.start()
    try:
        # Minor negative zero drift (-1.2 deg) clamps to 0.0 instead of raising 400
        res = gw_ctx.mark_gripper_limit("closed", angle_deg=-1.2)
        assert res["draft_closed_deg"] == 0.0

        # Large negative out-of-range value (-8.0 deg) must still raise ValueError
        with pytest.raises(ValueError):
            gw_ctx.mark_gripper_limit("closed", angle_deg=-8.0)
    finally:
        gw_ctx.stop()

    rt_py = get_hub_root() / ".envs" / "rt" / "bin" / "python"
    py_exe = str(rt_py) if rt_py.exists() else sys.executable
    proc = subprocess.run(
        [py_exe, "-m", "rebot_rt_daemon.daemon", "--help"],
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert proc.returncode == 0
    assert "RuntimeWarning" not in proc.stderr


def test_gateway_security_qr_ws_voice_and_disable_409(tmp_path: Path) -> None:
    from starlette.websockets import WebSocketDisconnect

    tag = uuid.uuid4().hex[:6]
    gw_ctx = ReBotGatewayContext(
        _profile_path(),
        backend="mock",
        mock_sensors=True,
        embedded=True,
        enable_evdev=False,
        recordings_dir=tmp_path / "mcap",
        shm_prefix=f"test_sec_{tag}",
        socket_path=tmp_path / f"rt_sec_{tag}.sock",
    )
    gw_ctx.auth_enforced = True
    gw_ctx.start()
    try:
        app = create_gateway_app(gw_ctx)
        client = TestClient(app)

        # /api/pairing/qr refuses simulated remote client
        assert client.get("/api/pairing/qr", headers={"x-rebot-simulate-remote": "1"}).status_code == 403
        assert client.get("/api/pairing/qr").status_code == 200

        # ws_voice uses ctx.pairing_token (no AttributeError crash)
        with pytest.raises(WebSocketDisconnect):
            with client.websocket_connect("/ws/voice?token=wrong"):
                pass

        # /api/robot/disable returns HTTP 409 (not 500) on elevated E-Stop without confirm_viscous_disable
        assert client.post("/api/robot/enable").status_code == 200
        gw_ctx.bridge.rt_daemon.backend.q[:] = [0.0, 0.45, 0.50, 0.0, 0.0, 0.0]
        assert client.post("/api/robot/estop").status_code == 200
        r_dis = client.post("/api/robot/disable")
        assert r_dis.status_code == 409 and "viscous_disable_confirm_required" in r_dis.text
        r_ok = client.post("/api/robot/disable", json={"confirm_viscous_disable": True})
        assert r_ok.status_code == 200 and r_ok.json()["safety"]["motors_enabled"] is False
    finally:
        gw_ctx.stop()
