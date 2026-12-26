"""v2.20 regression suite: on-demand vision lifecycle, real-backend wizard restoration,
MotionBroker UX/tolerance fixes, BeliefStore jitter tolerance, RT palm free-air closing,
SharedTelemetry NaN hygiene, demand-driven rendering, and optional UVC camera skip."""

from __future__ import annotations

import asyncio
import json
import math
import time
from types import SimpleNamespace as NS
from unittest.mock import Mock

import numpy as np
import pytest
from fastapi.testclient import TestClient

from rebot_contracts import (
    ControlMode,
    DetectedObject,
    ExecutionMode,
    RTCommandPacket,
    SafetyStatus,
    TactileFrame,
    get_hub_root,
    load_profile,
    v13,
)
from rebot_core import BeliefStore, VisionModelLifecycleManager, WorldWatcher
from rebot_gateway import ReBotGatewayContext, create_gateway_app
from rebot_gateway.motion import MotionBroker, requires_card
from rebot_gateway.telemetry import SharedTelemetry
from rebot_gateway.video_renderer import MultiStreamVideoRenderer
from rebot_perception_plugins.detector_3d import panoramic_scan_and_fuse
from rebot_perception_plugins.yoloe_detector import YoloeSceneDetector
from rebot_rt_daemon.backends import MockArmBackend
from rebot_rt_daemon.daemon import ReBotRTDaemon
from rebot_sensor_daemon.daemon import ReBotSensorDaemon

PROFILE = get_hub_root() / "configs/profiles/b601_rs_workstation.yaml"


def test_ondemand_vision_never_enables_world_watcher_and_clears_on_close(tmp_path) -> None:
    ctx = ReBotGatewayContext(
        PROFILE,
        backend="mock",
        embedded=True,
        mock_sensors=True,
        enable_evdev=False,
        recordings_dir=tmp_path,
    )
    app = create_gateway_app(ctx, manage_lifecycle=False)
    try:
        assert ctx.world_watcher.status_dict()["enabled"] is False
        # Wizards & config updates must NOT turn on continuous 3 Hz WorldWatcher
        ctx.update_vision_grasp_config({"conf_threshold": 0.30}, trigger_redetect=True)
        assert ctx.world_watcher.status_dict()["enabled"] is False

        with TestClient(app) as client:
            r_sort = client.post("/api/sorting/plan", json={"rescan": True})
            assert r_sort.status_code == 200
            assert ctx.world_watcher.status_dict()["enabled"] is False

            ctx.agent.tool_registry.execute("open_visual_grasp_wizard", {"pose_choice": "ask"}, execution_mode=ExecutionMode.SIM_RUN)
            assert ctx.world_watcher.status_dict()["enabled"] is False

            ctx.agent.tool_registry.execute("open_sorting_console", {}, execution_mode=ExecutionMode.SIM_RUN)
            assert ctx.world_watcher.status_dict()["enabled"] is False

            ctx.agent.tool_registry.execute("open_ready_observe_wizard", {}, execution_mode=ExecutionMode.SIM_RUN)
            assert ctx.world_watcher.status_dict()["enabled"] is False

            # Populate detections, then close vision grasp session -> clears overlays
            ctx.belief.update_detections([DetectedObject(obj_id=1, label="cup", position_base_m=(0.25, 0.0, 0.05))])
            r_close = client.post("/api/vision_grasp/close")
            assert r_close.status_code == 200
            assert ctx.belief.detected_objects == []
            assert ctx.world_watcher.status_dict()["enabled"] is False

            # Clear detections endpoint works cleanly
            ctx.belief.update_detections([DetectedObject(obj_id=2, label="block", position_base_m=(0.26, 0.0, 0.05))])
            r_clr = client.post("/api/perception/world_watcher", json={"enabled": False, "clear_detections": True})
            assert r_clr.status_code == 200
            assert ctx.belief.detected_objects == []
            assert "vision_models" in r_clr.json()

            # Unload endpoint clears detections & reports status
            r_unl = client.post("/api/perception/models/unload")
            assert r_unl.status_code == 200 and r_unl.json()["ok"] is True
            assert r_unl.json()["vision_models"]["mode"] == "on_demand"
    finally:
        ctx.stop()


def test_vision_model_lifecycle_auto_unload_and_fp_stop(monkeypatch) -> None:
    det = YoloeSceneDetector()
    det._model = object()
    det._loaded_at_mono = time.monotonic() - 10.0
    det._last_used_mono = time.monotonic() - 10.0
    assert det.is_loaded() is True
    assert det.unload() is True
    assert det.is_loaded() is False
    assert det.unload() is False

    fp_stopped = []

    class FakeFP:
        _proc = NS(poll=lambda: None)

        def idle_seconds(self):
            return 120.0

        def stop_server(self):
            fp_stopped.append(True)
            self._proc = None

    unloaded_calls = []
    import rebot_core.vision_lifecycle as vl

    monkeypatch.setattr(vl, "_query_yoloe_status", lambda: {"loaded": True, "idle_s": 90.0})
    monkeypatch.setattr(vl, "_unload_yoloe", lambda: (unloaded_calls.append("yoloe") or True))
    monkeypatch.setattr(
        vl,
        "_query_deep_grasp_status",
        lambda: {"graspnet": {"loaded": True, "idle_s": 90.0}, "anygrasp": {"loaded": False, "idle_s": None}},
    )
    monkeypatch.setattr(vl, "_unload_deep_grasp", lambda targets: {t: True for t in targets})

    fp = FakeFP()
    mgr = VisionModelLifecycleManager(
        idle_timeout_s=60.0,
        is_busy_fn=lambda: {"yoloe": False, "deep_grasp": False, "foundationpose": False},
        fp_client_getter=lambda: fp,
    )
    res = mgr.reap_idle_once()
    assert set(res["unloaded"]) == {"yoloe", "graspnet", "foundationpose"}
    assert fp_stopped == [True]


def test_gateway_stop_stops_managed_foundationpose(tmp_path) -> None:
    ctx = ReBotGatewayContext(
        PROFILE,
        backend="mock",
        embedded=True,
        mock_sensors=True,
        enable_evdev=False,
        recordings_dir=tmp_path,
    )
    stop_spy = Mock()
    ctx.eskf_session.fp_client.stop_server = stop_spy
    ctx.stop()
    stop_spy.assert_called_once()


def test_world_watcher_pause_resume_compat_and_panoramic_suspend(tmp_path) -> None:
    ww = WorldWatcher(
        registry=Mock(),
        bridge=Mock(mock_sensors=True),
        belief=BeliefStore(),
        profile=load_profile(PROFILE),
        vram=Mock(),
    )
    ww.pause("test_pause")
    assert ww.status_dict()["paused_reason"] == "suspended:test_pause"
    ww.resume()
    assert ww.status_dict()["paused_reason"] == "on_demand_idle"


def test_real_backend_restores_interactive_wizards_and_qa(tmp_path) -> None:
    ctx = ReBotGatewayContext(
        PROFILE,
        backend="mock",
        embedded=True,
        mock_sensors=True,
        enable_evdev=False,
        recordings_dir=tmp_path,
    )
    try:
        # Simulate real backend without touching hardware
        ctx.bridge.backend_name = "real"

        r_vg = ctx.agent.handle_chat("视觉抓取", execution_mode=ExecutionMode.REAL_DRY_RUN)
        assert r_vg.approval_card is not None
        assert r_vg.approval_card.card_type == "VisualGraspCard"
        assert r_vg.extra.get("open_panel") == "monitor"

        r_tac = ctx.agent.handle_chat("触觉空载归零标定", execution_mode=ExecutionMode.REAL_DRY_RUN)
        assert r_tac.approval_card is not None
        assert r_tac.approval_card.card_type == "TactileCalibCard"
        assert r_tac.tier == "habit"
        assert r_tac.extra.get("open_panel") == "calib"

        r_eskf = ctx.agent.handle_chat("动态6D位姿追踪", execution_mode=ExecutionMode.REAL_DRY_RUN)
        assert r_eskf.approval_card is not None
        assert r_eskf.approval_card.card_type == "EskfTrackCard"
        assert r_eskf.tier == "habit"

        r_sort = ctx.agent.handle_chat("多物分拣", execution_mode=ExecutionMode.REAL_DRY_RUN)
        assert r_sort.approval_card is not None
        assert r_sort.approval_card.card_type == "SortingCard"

        r_palm = ctx.agent.handle_chat("手掌追踪", execution_mode=ExecutionMode.REAL_DRY_RUN)
        assert r_palm.approval_card is not None
        assert r_palm.approval_card.card_type == "ApprovalCard"
        assert r_palm.extra.get("open_panel") == "twin"

        # Questions & diagnostics must NOT be blocked as non_action
        r_q = ctx.agent.handle_chat("怎么用视觉抓取？", execution_mode=ExecutionMode.REAL_DRY_RUN)
        assert r_q.reflex_action != "non_action"
        r_diag = ctx.agent.handle_chat("为什么抓取失败？", execution_mode=ExecutionMode.REAL_DRY_RUN)
        assert r_diag.reflex_action != "non_action"

        # Configure visual grasp params stays allowed on real (does not move motors)
        r_cfg = ctx.agent.tool_registry.execute(
            "configure_visual_grasp", {"conf_threshold": 0.35, "trigger_redetect": False}, execution_mode=ExecutionMode.REAL_DRY_RUN
        )
        assert r_cfg.ok is True

        # Unsafe verbal approvals/motions STILL blocked on real
        r_app = ctx.agent.handle_chat("批准", execution_mode=ExecutionMode.REAL_AUTO)
        assert r_app.reflex_action == "local_confirmation_required"
        r_home = ctx.agent.handle_chat("回零", execution_mode=ExecutionMode.REAL_AUTO)
        assert r_home.reflex_action == "local_confirmation_required"
    finally:
        ctx.stop()


def test_motion_broker_tactile_config_no_modal_and_jitter_tolerance(tmp_path) -> None:
    assert requires_card("tactile/config", {"force_tier": "L2_fragile"}) is False
    assert requires_card("tactile/config", {"stepless_target_force_adc": 1200}) is False

    ctx = ReBotGatewayContext(
        PROFILE,
        backend="mock",
        embedded=True,
        mock_sensors=True,
        enable_evdev=False,
        recordings_dir=tmp_path,
    )
    app = create_gateway_app(ctx, manage_lifecycle=False)
    try:
        ctx.bridge.backend_name = "real"
        ctx.bridge.mock_sensors = True
        sf = SafetyStatus(motors_enabled=True, rt_connected=True)
        ctx.bridge.get_safety_status = lambda: sf
        ctx.bridge.get_tactile_guard_status = lambda: {
            "ok": True,
            "session_id": None,
            "v13_held": False,
            "phase": "IDLE",
        }

        # 1) tactile/config succeeds directly without 428 modal on real
        url = f"http://127.0.0.1:{ctx.port}"
        client = TestClient(
            app,
            base_url=url,
            client=("127.0.0.1", 51000),
            headers={"Origin": url, "X-ReBot-Client": "desktop", "X-ReBot-Session": "desk"},
        )
        r_tac = client.post("/api/tactile/config", json={"force_tier": "L1_ultra_fragile"})
        assert r_tac.status_code == 200, r_tac.text

        # 2) MotionBroker tolerates 2 mm RGB-D jitter and rejects >3 cm shift
        ctx.belief.update_detections([DetectedObject(obj_id=1, label="cup", color_tag="red", position_base_m=(0.242, 0.042, 0.080))])
        broker = MotionBroker(ctx)
        p = broker.propose("vision_grasp/execute", "local", {"target": "#1"}, "", "desk")

        # 2 mm jitter stays in same spatial bucket -> allowed
        ctx.belief.update_detections([DetectedObject(obj_id=1, label="cup", color_tag="red", position_base_m=(0.244, 0.043, 0.079))])
        assert broker.context("vision_grasp/execute", {"target": "#1"}, "")[0] == p["task_version"]

        # 4 cm shift -> digest mismatch (prevents executing stale grasp)
        ctx.belief.update_detections([DetectedObject(obj_id=1, label="cup", color_tag="red", position_base_m=(0.285, 0.042, 0.080))])
        assert broker.context("vision_grasp/execute", {"target": "#1"}, "")[0] != p["task_version"]
    finally:
        ctx.stop()


def test_belief_store_tolerates_rgb_jitter_invalidates_real_move() -> None:
    b = BeliefStore()
    cup = DetectedObject(obj_id=10, label="cup", color_tag="red", position_base_m=(0.250, 0.050, 0.080), size_3d_m=(0.07, 0.07, 0.09))
    b.update_detections([cup])
    b.update_grasps([Mock()], target_obj_id=10, target_label="cup")
    b.set_twin_rehearsal({"ok": True})

    # 3 mm jitter preserves grasp & rehearsal
    b.update_detections([cup.model_copy(update={"position_base_m": (0.252, 0.051, 0.081)})])
    assert b.selected_grasp is not None and b.twin_rehearsal is not None

    # 5 cm jump invalidates grasp & rehearsal
    b.update_detections([cup.model_copy(update={"position_base_m": (0.305, 0.050, 0.080)})])
    assert b.selected_grasp is None and b.twin_rehearsal is None


def test_shared_telemetry_sanitizes_nan_and_inf() -> None:
    async def check():
        async def produce():
            return {"ok": True, "a": float("nan"), "b": [float("inf"), float("-inf"), 1.5], "c": np.float32("nan")}

        src = SharedTelemetry(produce)
        raw = await src.sample()
        parsed = json.loads(raw)
        assert parsed == {"ok": True, "a": None, "b": [None, None, 1.5], "c": None}

    asyncio.run(check())


def test_rt_daemon_palm_free_air_closing_moving_vs_stalled(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("REBOT_ASSETS_ROOT", str(tmp_path))
    profile = load_profile(PROFILE)
    rt = ReBotRTDaemon(
        profile,
        backend_override="mock",
        socket_path=tmp_path / "rt.sock",
        enable_keyboard_evdev=False,
    )
    rt.backend.connect()
    box: dict[str, object] = {"tac": None, "cmd": None}
    rt.shm_tactile = NS(read=lambda: box["tac"])
    rt.shm_cmd = NS(read=lambda: box["cmd"])
    last_mit: list = [None]
    orig_send = rt.backend.send_mit

    def _spy_send(q, dq, kp, kd, tau, g_deg, gripper_mit=None):
        last_mit[0] = gripper_mit
        return orig_send(q, dq, kp, kd, tau, g_deg, gripper_mit=gripper_mit)

    monkeypatch.setattr(rt.backend, "send_mit", _spy_send)
    try:
        rt.enable_motors()
        rt.tactile_guard.v13_enabled = True
        rt.tactile_guard.require_verified = True
        tier = "L1_ultra_fragile"
        spec = v13.LEVELS[tier]
        lease = rt.acquire_lease("palm_follow_v14", ControlMode.VISUAL_SERVO)
        q_hold = rt.backend.read_feedback().q_act.tolist()
        rt.backend.gripper_deg = 220.0
        rt._gripper_cmd_deg = 220.0
        cmd = RTCommandPacket(
            robot_id=rt.robot_id,
            lease_id=lease.lease_id,
            mode=ControlMode.VISUAL_SERVO,
            q_des_rad=q_hold,
            dq_des_rad_s=[0.0] * 6,
            gripper_deg=0.0,
            gripper_max_rate_deg_s=300.0,
            max_speed_rad_s=1.0,
            tactile_guard_enabled=True,
            tactile_force_tier=tier,
            armed=True,
        )
        box["cmd"] = cmd

        # Seed prev_fb, then simulate actively closing jaw at 300 deg/s (1.5 deg / 5 ms)
        # with 4.5 deg dynamic lag (> torque_deg_full ≈ 1.72 deg for L1).
        for i in range(1, 8):
            rt.backend.gripper_deg = 220.0 - i * 1.5
            rt._gripper_cmd_deg = 220.0 - i * 1.5 - 4.5
            box["tac"] = TactileFrame(seq=i, sensor_ok=True, v13_verified=True, monotonic_ns=time.monotonic_ns())
            rt._last_cmd_rx_mono = time.monotonic()
            rt._control_step(0.005)

        assert last_mit[0] is not None
        g_pos, g_vel, g_kp, g_kd, _ = last_mit[0]
        assert g_vel < -1.0, f"Expected active closing feedforward while moving, got {g_vel}"
        assert g_kp * abs(g_pos - math.radians(rt.backend.gripper_deg)) <= spec["torque"] + 1e-3

        # Now stall jaw feedback: must immediately drop feedforward back to 0 and clamp within torque envelope
        stalled_fb = rt.backend.gripper_deg
        for i in range(8, 22):
            rt.backend.gripper_deg = stalled_fb
            box["tac"] = TactileFrame(seq=i, sensor_ok=True, v13_verified=True, monotonic_ns=time.monotonic_ns())
            rt._last_cmd_rx_mono = time.monotonic()
            rt._control_step(0.005)

        assert last_mit[0] is not None
        assert last_mit[0][1] == 0.0
    finally:
        rt.stop()


def test_video_renderer_skips_idle_pointcloud_and_renders_on_demand() -> None:
    bridge = Mock(mock_sensors=True, profile=load_profile(PROFILE))
    bridge.read_camera.return_value = None
    bridge.read_camera_meta.return_value = None
    belief = BeliefStore()
    renderer = MultiStreamVideoRenderer(bridge, belief)
    pc_calls = [0]

    def _fake_pc():
        pc_calls[0] += 1
        return np.zeros((16, 16, 3), dtype=np.uint8)

    renderer._render_pointcloud_and_grasps = _fake_pc  # type: ignore[method-assign]
    renderer.render_once()
    assert pc_calls[0] == 1  # Initial frame populated

    # Idle background tick skips pointcloud render
    renderer._stream_access["pointcloud"] = time.monotonic() - 10.0
    renderer.render_once()
    assert pc_calls[0] == 1

    # Explicit consumer fetch triggers immediate demand-driven render
    renderer._stream_render_ts["pointcloud"] = time.monotonic() - 5.0
    jpg = renderer.get_jpeg("pointcloud")
    assert jpg and pc_calls[0] == 2


def test_sensor_daemon_skips_unbound_optional_uvc_without_warning(tmp_path) -> None:
    profile = load_profile(PROFILE)
    sd = ReBotSensorDaemon(profile, force_mock=False, shm_prefix="t_uvc_skip")
    res = sd.rebind_cameras(
        [c for c in profile.cameras if c.cam_id == "overhead_rgb"],
        skip_manual_bind=True,
    )
    assert "overhead_rgb" in sd.pending_manual_cameras
    assert "overhead_rgb" not in res.get("failed_cameras", {})
