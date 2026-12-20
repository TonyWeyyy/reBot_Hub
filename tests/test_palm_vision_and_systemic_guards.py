"""Regression tests for palm_follow_v14, mujoco_teleop_v15, NL separation, and systemic safety guards."""

from __future__ import annotations

import math
import threading
import time
import uuid
from types import SimpleNamespace
from typing import Any
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient
from rebot_agent import SkillLoader
from rebot_contracts import (
    ENV_SESSION_DIR,
    ControlMode,
    DetectedObject,
    ExecutionMode,
    SafetyStatus,
    get_hub_root,
    init_hub_logging,
    load_profile,
    shutdown_hub_logging,
)
from rebot_core import BeliefStore, PluginExecutionContext, PluginRegistry, VramSlotManager, WorldWatcher
from rebot_gateway import ReBotGatewayContext, create_gateway_app
from rebot_sensor_daemon.tactile.sen0705_rs485 import SEN0705TactileDriver


def _profile_path() -> Path:
    return get_hub_root() / "configs" / "profiles" / "b601_rs_gemini305_soft_tactile.yaml"


def _make_fake_landmarks(u_norm: float, v_norm: float, pinch_norm: float = 0.08) -> list[SimpleNamespace]:
    lms = [SimpleNamespace(x=u_norm, y=v_norm, z=0.0) for _ in range(21)]
    lms[4] = SimpleNamespace(x=max(0.0, u_norm - pinch_norm * 0.5), y=v_norm, z=0.0)
    lms[8] = SimpleNamespace(x=min(1.0, u_norm + pinch_norm * 0.5), y=v_norm, z=0.0)
    lms[9] = SimpleNamespace(x=u_norm, y=v_norm, z=0.0)
    return lms


def test_palm_v14_and_twin_v15_nl_routing_and_skills(tmp_path: Path) -> None:
    loader = SkillLoader()
    skills = {s.name: s for s in loader.list_skills()}
    assert "palm_vision_tracking" in skills and skills["palm_vision_tracking"].has_workflow
    assert "digital_twin_teleop_v15" in skills and skills["digital_twin_teleop_v15"].has_workflow
    assert len(loader.load_workflow("palm_vision_tracking").nodes) >= 2
    assert len(loader.load_workflow("digital_twin_teleop_v15").nodes) >= 2

    tag = uuid.uuid4().hex[:6]
    ctx = ReBotGatewayContext(
        _profile_path(),
        backend="mock",
        mock_sensors=True,
        embedded=True,
        enable_evdev=False,
        recordings_dir=tmp_path / "mcap",
        shm_prefix=f"t_nl_{tag}",
        socket_path=tmp_path / f"rt_nl_{tag}.sock",
    )
    ctx.start()
    try:
        client = TestClient(create_gateway_app(ctx))
        for phrase in ("我想做机械臂追踪手掌项目", "我想做视觉追踪", "开启手掌跟随", "Track my palm"):
            r = client.post("/api/agent/chat", json={"message": phrase, "execution_mode": "SIM_RUN"})
            assert r.status_code == 200
            body = r.json()
            assert body["reflex_action"] == "palm_follow_v14_proposed"
            assert body["proposed_graph"]["nodes"][0]["plugin"] == "visual_servo.palm_follow_v14"

        for phrase in ("我想做数字孪生控制机械臂", "开启数字孪生遥操", "启动mujoco控制"):
            r = client.post("/api/agent/chat", json={"message": phrase, "execution_mode": "SIM_RUN"})
            assert r.status_code == 200
            body = r.json()
            assert body["reflex_action"] == "digital_twin_v15_proposed"
            assert body["proposed_graph"]["nodes"][0]["plugin"] == "teleop.digital_twin_v15"

        assert client.post("/api/agent/chat", json={"message": "暂停手掌追踪", "execution_mode": "SIM_RUN"}).json()["reflex_action"] == "palm_follow_v14_pause"
        assert client.post("/api/agent/chat", json={"message": "恢复手掌追踪", "execution_mode": "SIM_RUN"}).json()["reflex_action"] == "palm_follow_v14_resume"
        assert client.post("/api/agent/chat", json={"message": "停止手掌追踪", "execution_mode": "SIM_RUN"}).json()["reflex_action"] == "palm_follow_v14_stop"
        assert client.post("/api/agent/chat", json={"message": "停止数字孪生控制", "execution_mode": "SIM_RUN"}).json()["reflex_action"] == "digital_twin_v15_stop"

        # Real-backend REAL_DRY_RUN offers both Real Follow and 3D Virtual Twin Preview actions
        ctx.bridge.backend_name = "real"
        try:
            r_real_dry = client.post("/api/agent/chat", json={"message": "我想做手掌追踪", "execution_mode": "REAL_DRY_RUN"}).json()
            assert r_real_dry["approval_card"]["actions"] == ["approve_run_real", "approve_run_sim", "cancel"]
        finally:
            ctx.bridge.backend_name = "mock"
    finally:
        ctx.stop()


def test_palm_follow_v14_live_4layer_pipeline_and_virtual_preview(tmp_path: Path, monkeypatch: Any) -> None:
    import rebot_teleop_plugins.palm_follow_v14 as pv14_mod

    # Patch PalmDetector to yield stable off-center palm & pinch landmarks without needing a human photo
    class _FakePalmDetector:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            self.backend = "cpu_stub"
            self._n = 0

        def detect_rgb(self, color_rgb: np.ndarray) -> Any:
            self._n += 1
            h, w = color_rgb.shape[:2]
            u, v = int(w * 0.72), int(h * 0.35)
            pinch_n = 0.02 if self._n >= 8 else 0.20
            return u, v, _make_fake_landmarks(u / w, v / h, pinch_n)

        def close(self) -> None:
            pass

    monkeypatch.setattr(pv14_mod, "PalmDetector", _FakePalmDetector)

    tag = uuid.uuid4().hex[:6]
    ctx = ReBotGatewayContext(
        _profile_path(),
        backend="mock",
        mock_sensors=True,
        embedded=True,
        enable_evdev=False,
        recordings_dir=tmp_path / "mcap",
        shm_prefix=f"t_v14_{tag}",
        socket_path=tmp_path / f"rt_v14_{tag}.sock",
    )
    ctx.start()
    try:
        # Provide a clean synthetic 0.48 m depth map in camera SHM so 5-frame DepthProtectionChain locks on fast
        deadline = time.monotonic() + 2.0
        while ctx.bridge.read_camera("wrist_rgbd") is None and time.monotonic() < deadline:
            time.sleep(0.05)
        orig_read_cam = ctx.bridge.read_camera

        def _read_cam_with_palm_depth(cam_id: str = "wrist_rgbd", **kw: Any) -> Any:
            frm = orig_read_cam(cam_id, **kw)
            if frm is None:
                return None
            rgb, depth_m, meta = frm
            d_syn = np.full(rgb.shape[:2], 0.48, dtype=np.float32) if depth_m is not None else None
            return rgb, d_syn, meta

        monkeypatch.setattr(ctx.bridge, "read_camera", _read_cam_with_palm_depth)

        client = TestClient(create_gateway_app(ctx))
        q_start = np.asarray(ctx.bridge.read_joint_state().q_act_rad, dtype=np.float64)

        r_chat = client.post("/api/agent/chat", json={"message": "我想做机械臂追踪手掌项目", "execution_mode": "SIM_RUN"})
        assert r_chat.status_code == 200
        gid = r_chat.json()["proposed_graph"]["graph_id"]

        r_app = client.post("/api/agent/approve", json={"graph_id": gid, "execution_mode": "SIM_RUN"})
        assert r_app.status_code == 200 and r_app.json()["ok"] is True

        # Wait for palm_v14 startup: moves arm to HOME pose and holds in following=False standby until Spacebar!
        t_ready = time.monotonic() + 2.5
        while time.monotonic() < t_ready:
            st_v14 = ctx.palm_v14.status_dict()
            if st_v14["active"] and st_v14["servo_ticks"] >= 10:
                break
            time.sleep(0.05)

        st_standby = ctx.palm_v14.status_dict()
        assert st_standby["active"] is True
        assert st_standby["following"] is False
        assert st_standby["fsm_mode"] in ("HOLD", "IDLE")
        q_at_home = np.asarray(ctx.bridge.read_joint_state().q_act_rad, dtype=np.float64)
        home_ref = np.asarray(ctx.profile.primary_robot().home_joints_rad, dtype=np.float64)
        assert float(np.max(np.abs(q_at_home - home_ref))) < 0.08

        # Spacebar / verbal resume starts tracking
        r_start_follow = client.post("/api/agent/chat", json={"message": "开始追踪", "execution_mode": "SIM_RUN"})
        assert r_start_follow.status_code == 200 and r_start_follow.json()["reflex_action"] == "palm_follow_v14_resume"

        # Wait past L0 200ms watchdog & 5-frame depth recovery
        t_end = time.monotonic() + 2.5
        while time.monotonic() < t_end:
            st_v14 = ctx.palm_v14.status_dict()
            if st_v14["active"] and st_v14["following"] and st_v14["servo_ticks"] >= 25 and st_v14["visible"]:
                break
            time.sleep(0.05)

        time.sleep(0.35)
        st_v14 = ctx.palm_v14.status_dict()
        assert st_v14["active"] is True
        assert st_v14["following"] is True
        assert st_v14["visible"] is True
        assert st_v14["fsm_mode"] in ("TRACKING", "DOCKING", "HOLDING")
        assert st_v14["palm_world_xyz"] is not None and len(st_v14["palm_world_xyz"]) == 3
        assert st_v14["camera_ray_end_xyz"] is not None
        assert st_v14["servo_ticks"] >= 15
        assert st_v14["last_error"] == ""
        assert ctx.bridge.get_safety_status().watchdog_tripped is False

        q_now = np.asarray(ctx.bridge.read_joint_state().q_act_rad, dtype=np.float64)
        assert float(np.max(np.abs(q_now - q_at_home))) > 1e-3 or float(np.max(np.abs(q_now - q_start))) > 1e-3
        assert any(o.label == "human_palm" for o in ctx.belief.detected_objects)

        # Pause & Stop cleanly
        assert client.post("/api/agent/chat", json={"message": "暂停手掌追踪", "execution_mode": "SIM_RUN"}).json()["reflex_action"] == "palm_follow_v14_pause"
        assert ctx.palm_v14.status_dict()["following"] is False
        assert client.post("/api/agent/chat", json={"message": "停止手掌追踪", "execution_mode": "SIM_RUN"}).json()["reflex_action"] == "palm_follow_v14_stop"
        assert ctx.palm_v14.status_dict()["active"] is False
        assert not any(o.label == "human_palm" for o in ctx.belief.detected_objects)

        # Virtual Digital Twin Preview mode (never engages motors)
        ctx.bridge.disable_motors()
        dl_dis = time.monotonic() + 10.0
        while time.monotonic() < dl_dis and ctx.bridge.get_safety_status().motors_enabled:
            time.sleep(0.05)
        assert ctx.bridge.get_safety_status().motors_enabled is False
        r_vp = client.post("/api/palm_follow/start", json={"virtual_preview": True, "cam_id": "wrist_rgbd"}).json()
        assert r_vp["ok"] is True
        time.sleep(0.45)
        vp_state = ctx.palm_v14.status_dict()
        assert vp_state["active"] is True and vp_state["virtual_preview"] is True
        assert vp_state["q_virtual_rad"] is not None and len(vp_state["q_virtual_rad"]) == 6
        assert ctx.bridge.get_safety_status().motors_enabled is False
        client.post("/api/palm_follow/stop")
    finally:
        ctx.stop()


def test_digital_twin_v15_bidirectional_control_safety_armor(tmp_path: Path) -> None:
    tag = uuid.uuid4().hex[:6]
    ctx = ReBotGatewayContext(
        _profile_path(),
        backend="mock",
        mock_sensors=True,
        embedded=True,
        enable_evdev=False,
        recordings_dir=tmp_path / "mcap",
        shm_prefix=f"t_v15_{tag}",
        socket_path=tmp_path / f"rt_v15_{tag}.sock",
    )
    ctx.start()
    try:
        client = TestClient(create_gateway_app(ctx))

        r_chat = client.post("/api/agent/chat", json={"message": "我想做数字孪生控制机械臂", "execution_mode": "SIM_RUN"})
        assert r_chat.status_code == 200 and r_chat.json()["reflex_action"] == "digital_twin_v15_proposed"
        gid = r_chat.json()["proposed_graph"]["graph_id"]

        r_app = client.post("/api/agent/approve", json={"graph_id": gid, "execution_mode": "SIM_RUN"})
        assert r_app.status_code == 200 and r_app.json()["ok"] is True

        deadline = time.monotonic() + 1.5
        while not ctx.twin_v15.is_active and time.monotonic() < deadline:
            time.sleep(0.03)
        assert ctx.twin_v15.is_active is True
        assert ctx.twin_v15.status_dict()["armed"] is False

        # > 8 deg alignment error must block arming
        q0 = list(ctx.bridge.read_joint_state().q_act_rad)
        bad_q = [q0[0] + math.radians(15.0)] + q0[1:]
        client.post("/api/twin/teleop/command", json={"mode": "JOINT", "q_des_rad": bad_q})
        arm_bad = client.post("/api/twin/teleop/arm", json={"armed": True}).json()
        assert arm_bad["ok"] is False and arm_bad["error"] == "pre_arm_alignment_exceeded"
        assert arm_bad["twin_teleop"]["armed"] is False

        # Sync -> ARM succeeds
        r_sync = client.post("/api/twin/teleop/sync").json()
        assert r_sync["twin_teleop"]["align_err_deg"] == 0.0
        arm_ok = client.post("/api/twin/teleop/arm", json={"armed": True}).json()
        assert arm_ok["ok"] is True and arm_ok["twin_teleop"]["armed"] is True

        # JOINT mode target delta moves robot smoothly
        q_target = list(q0)
        q_target[0] = q0[0] + 0.12
        client.post("/api/twin/teleop/command", json={"mode": "JOINT", "q_des_rad": q_target, "max_speed_deg_s": 30.0})
        time.sleep(0.45)
        q_after_joint = list(ctx.bridge.read_joint_state().q_act_rad)
        assert abs(q_after_joint[0] - q0[0]) > 0.02
        assert ctx.bridge.get_safety_status().watchdog_tripped is False

        # IK_3D target sphere solves Pinocchio IK and commands robot
        r_ik = client.post("/api/twin/teleop/command", json={"mode": "IK_3D", "ik_target_xyz": [0.24, -0.10, 0.28]}).json()
        assert r_ik["ok"] is True
        assert r_ik["twin_teleop"]["mode"] == "IK_3D"
        assert r_ik["twin_teleop"]["ik_residual_mm"] < 25.0
        time.sleep(0.35)
        assert ctx.bridge.get_safety_status().watchdog_tripped is False

        # Verbal stop disarms and closes cleanly
        r_stop = client.post("/api/agent/chat", json={"message": "停止数字孪生控制", "execution_mode": "SIM_RUN"}).json()
        assert r_stop["reflex_action"] == "digital_twin_v15_stop"
        assert ctx.twin_v15.is_active is False
    finally:
        ctx.stop()


def test_plugin_registry_central_real_motor_and_estop_guard() -> None:
    profile = load_profile(_profile_path())
    profile.primary_robot().calibration_status.gravity_stale = False
    profile.primary_robot().calibration_status.handeye_stale = False
    profile.primary_robot().calibration_status.tactile_stale = False
    profile.primary_robot().calibration_status.mit_gains_stale = False

    belief = BeliefStore()
    vram = VramSlotManager()
    registry = PluginRegistry()
    registry.discover_builtin_plugins()

    class _RealStubBridge:
        backend_name = "real"
        mock_sensors = False

        def __init__(self) -> None:
            self.safety = SafetyStatus(robot_id="b601_rs_primary", motors_enabled=False, estop_latched=False)

        def get_safety_status(self) -> SafetyStatus:
            return self.safety

        def read_joint_state(self) -> Any:
            return belief.joint_state

        def read_camera(self, cam_id: str = "wrist_rgbd") -> Any:
            return (np.zeros((24, 24, 3), dtype=np.uint8), None, None)

    stub = _RealStubBridge()
    for mode in (ExecutionMode.REAL_STEP, ExecutionMode.REAL_AUTO):
        ctx = PluginExecutionContext(bridge=stub, belief=belief, profile=profile, vram=vram, execution_mode=mode)
        for pid, prm in (
            ("teleop.device_arm", {"device_id": "palm_vision_v15", "arm": True}),
            ("visual_servo.palm_follow_v14", {"action": "start", "virtual_preview": False}),
            ("teleop.digital_twin_v15", {"action": "arm"}),
            ("grasp.execute_pick", {"target": "blue_cup"}),
            ("force.constant_force_wipe", {}),
        ):
            res = registry.execute_plugin(pid, ctx, prm)
            assert res.ok is False, pid
            assert res.error == "real_motors_disabled", (pid, res)

    # Opening v15 Digital Twin console (DISARMED), disarming, and DRY_RUN remain allowed
    step_ctx = PluginExecutionContext(bridge=stub, belief=belief, profile=profile, vram=vram, execution_mode=ExecutionMode.REAL_STEP)
    assert registry.execute_plugin("teleop.digital_twin_v15", step_ctx, {"action": "open"}).ok is True
    assert registry.execute_plugin("teleop.digital_twin_v15", step_ctx, {"action": "close"}).ok is True
    assert registry.execute_plugin("teleop.device_arm", step_ctx, {"device_id": "palm_vision_v15", "arm": False}).ok is True

    # E-Stop latch blocks L2 motion even if motors_enabled=True
    stub.safety = SafetyStatus(robot_id="b601_rs_primary", motors_enabled=True, estop_latched=True)
    res_estop = registry.execute_plugin("grasp.execute_pick", step_ctx, {"target": "blue_cup"})
    assert res_estop.ok is False and res_estop.error == "estop_or_m6_latched"


def test_world_watcher_skips_unreachable_objects_and_avoids_error_log_spam(tmp_path: Path, monkeypatch: Any) -> None:
    log_root = tmp_path / "hub_log"
    monkeypatch.delenv(ENV_SESSION_DIR, raising=False)
    monkeypatch.setenv("REBOT_HUB_LOG_DIR", str(log_root))
    session_dir = init_hub_logging(
        component="test_ww",
        backend="mock",
        profile="b601_rs_gemini305_soft_tactile",
        log_root=log_root,
        attach_uvicorn=False,
        force_new_session=True,
    )
    try:
        profile = load_profile(_profile_path())
        belief = BeliefStore()
        vram = VramSlotManager()
        registry = PluginRegistry()
        registry.discover_builtin_plugins()

        far_obj = DetectedObject(
            obj_id=1,
            label="paper_cup",
            color_tag="neutral",
            confidence=0.9,
            bbox_xyxy=(10.0, 10.0, 60.0, 90.0),
            position_base_m=(1.05, 0.20, 0.42),
            size_3d_m=(0.08, 0.08, 0.09),
            fragility_hint="L2_fragile",
        )

        class _WWStubBridge:
            backend_name = "mock"
            mock_sensors = False

            def read_joint_state(self) -> Any:
                return belief.joint_state

            def read_camera(self, cam_id: str = "wrist_rgbd") -> Any:
                return (np.zeros((10, 10, 3), dtype=np.uint8), None, None)

            def write_obstacles(self, field: Any) -> None:
                belief.update_obstacles(field)

        called: list[str] = []
        orig_exec = registry.execute_plugin

        def _spy_exec(plugin_id: str, ctx: PluginExecutionContext, params: dict[str, Any] | None = None, **kw: Any) -> Any:
            called.append(plugin_id)
            if plugin_id == "perception.detect_scene":
                belief.update_detections([far_obj])
                from rebot_core import PluginResult

                return PluginResult(ok=True, summary="stub far obj")
            return orig_exec(plugin_id, ctx, params, **kw)

        registry.execute_plugin = _spy_exec  # type: ignore[method-assign]

        ww = WorldWatcher(registry=registry, bridge=_WWStubBridge(), belief=belief, profile=profile, vram=vram)
        err_holder: list[BaseException] = []

        def _run_tick() -> None:
            try:
                ww.scan_once(force=True)
            except BaseException as exc:
                err_holder.append(exc)

        t = threading.Thread(target=_run_tick, name="rebot-world-watcher")
        t.start()
        t.join(timeout=2.0)
        assert not err_holder
        assert "perception.detect_scene" in called
        assert "perception.update_obstacles" in called
        assert "grasp.plan_candidates" not in called
        assert (session_dir / "errors.log").read_text(encoding="utf-8").strip() == ""
    finally:
        shutdown_hub_logging()


def test_sen0705_ch343p_resilience_defaults() -> None:
    drv = SEN0705TactileDriver()
    assert drv.timeout_s >= 0.12
    assert drv._max_consecutive_failures >= 8


def test_palm_follow_v14_zero_hotloop_rpc_frame_dedup_and_100hz_perf(tmp_path: Path, monkeypatch: Any) -> None:
    import rebot_teleop_plugins.palm_follow_v14 as pv14_mod

    detect_calls = {"count": 0}

    class _SpyPalmDetector:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            self.backend = "gpu_stub"

        def detect_rgb(self, color_rgb: np.ndarray) -> Any:
            detect_calls["count"] += 1
            h, w = color_rgb.shape[:2]
            u, v = int(w * 0.65), int(h * 0.42)
            return u, v, _make_fake_landmarks(u / w, v / h, 0.10)

        def close(self) -> None:
            pass

    monkeypatch.setattr(pv14_mod, "PalmDetector", _SpyPalmDetector)

    tag = uuid.uuid4().hex[:6]
    ctx = ReBotGatewayContext(
        _profile_path(),
        backend="mock",
        mock_sensors=True,
        embedded=True,
        enable_evdev=False,
        recordings_dir=tmp_path / "mcap",
        shm_prefix=f"t_perf_{tag}",
        socket_path=tmp_path / f"rt_perf_{tag}.sock",
    )
    ctx.start()
    try:
        deadline = time.monotonic() + 2.0
        while ctx.bridge.read_camera("wrist_rgbd") is None and time.monotonic() < deadline:
            time.sleep(0.02)

        # Freeze camera seq at 101 so vision loop sees duplicate frames and MUST deduplicate
        orig_read_cam = ctx.bridge.read_camera
        orig_read_meta = ctx.bridge.read_camera_meta

        def _frozen_meta(cam_id: str = "wrist_rgbd", **kw: Any) -> Any:
            meta = orig_read_meta(cam_id, **kw)
            if meta is not None:
                return meta.model_copy(update={"seq": 101})
            return None

        def _frozen_cam(cam_id: str = "wrist_rgbd", **kw: Any) -> Any:
            frm = orig_read_cam(cam_id, **kw)
            if frm is None:
                return None
            rgb, depth_m, meta = frm
            d_syn = np.full(rgb.shape[:2], 0.45, dtype=np.float32) if depth_m is not None else None
            return rgb, d_syn, meta.model_copy(update={"seq": 101})

        monkeypatch.setattr(ctx.bridge, "read_camera_meta", _frozen_meta)
        monkeypatch.setattr(ctx.bridge, "read_camera", _frozen_cam)

        rpc_threads: list[str] = []
        orig_get_safety = ctx.bridge.get_safety_status

        res = ctx.palm_v14.start(
            cam_id="wrist_rgbd",
            distance_m=0.35,
            move_to_home=False,
            virtual_preview=False,
            start_following=True,
        )
        assert res["ok"] is True

        # Wait for initial lease acquisition tick, then verify 0 get_safety_status RPCs during steady-state 100 Hz ticks
        t_lease = time.monotonic() + 1.0
        while ctx.palm_v14.status_dict()["servo_ticks"] < 3 and time.monotonic() < t_lease:
            time.sleep(0.01)

        def _spy_safety() -> Any:
            rpc_threads.append(threading.current_thread().name)
            return orig_get_safety()

        monkeypatch.setattr(ctx.bridge, "get_safety_status", _spy_safety)
        time.sleep(0.35)
        st = ctx.palm_v14.status_dict()
        ctx.palm_v14.stop()

        assert st["detector_backend"] == "mediapipe_gpu_stub"
        assert st["servo_ticks"] >= 25
        assert st["servo_hz"] >= 60.0
        assert "shield_flags" in st
        assert "rebot-v14-servo" not in rpc_threads, f"Hot servo loop called get_safety_status RPC: {rpc_threads}"
        assert detect_calls["count"] == 1, f"Expected frame dedup (1 detection for seq=101), got {detect_calls['count']}"
    finally:
        ctx.stop()


def test_fast_estop_nonblocking_with_slow_gpu_close_and_space_toggle(tmp_path: Path, monkeypatch: Any) -> None:
    import rebot_teleop_plugins.palm_follow_v14 as pv14_mod

    cfg_checked = pv14_mod._load_v14_cfg_for_profile(load_profile(_profile_path()))
    assert cfg_checked.safety.manipulability_threshold <= 0.003

    closed_evt = threading.Event()

    class _SlowClosePalmDetector:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            self.backend = "gpu_slow_close_stub"

        def detect_rgb(self, color_rgb: np.ndarray) -> Any:
            h, w = color_rgb.shape[:2]
            u, v = int(w * 0.6), int(h * 0.45)
            return u, v, _make_fake_landmarks(u / w, v / h, 0.12)

        def close(self) -> None:
            time.sleep(0.6)
            closed_evt.set()

    monkeypatch.setattr(pv14_mod, "PalmDetector", _SlowClosePalmDetector)

    tag = uuid.uuid4().hex[:6]
    ctx = ReBotGatewayContext(
        _profile_path(),
        backend="mock",
        mock_sensors=True,
        embedded=True,
        enable_evdev=False,
        recordings_dir=tmp_path / "mcap",
        shm_prefix=f"t_estop_{tag}",
        socket_path=tmp_path / f"rt_estop_{tag}.sock",
    )
    ctx.start()
    try:
        deadline = time.monotonic() + 2.0
        while ctx.bridge.read_camera("wrist_rgbd") is None and time.monotonic() < deadline:
            time.sleep(0.02)
        client = TestClient(create_gateway_app(ctx))

        r_start = client.post(
            "/api/palm_follow/start",
            json={"cam_id": "wrist_rgbd", "distance_m": 0.35, "move_to_home": False, "virtual_preview": False},
        )
        assert r_start.status_code == 200 and r_start.json()["ok"] is True
        # Live mode starts safely paused (following=False) awaiting Spacebar press
        assert r_start.json()["palm_follow"]["following"] is False

        # Spacebar/G toggle API: resume -> ACTIVE -> pause -> HOLD
        r_resume = client.post("/api/palm_follow/toggle", json={"following": True})
        assert r_resume.status_code == 200 and r_resume.json()["following"] is True
        r_pause = client.post("/api/palm_follow/toggle", json={"following": False})
        assert r_pause.status_code == 200 and r_pause.json()["following"] is False

        # /api/palm_follow/stop MUST also be non-blocking (< 0.25s) even with 600ms slow GPU detector.close()
        t_stop0 = time.monotonic()
        r_stop = client.post("/api/palm_follow/stop")
        dt_stop = time.monotonic() - t_stop0
        assert r_stop.status_code == 200
        assert dt_stop < 0.25, f"POST /api/palm_follow/stop took {dt_stop:.3f}s (blocked on vision teardown)"
        assert closed_evt.wait(timeout=2.0) is True
        closed_evt.clear()

        # Re-start and test E-Stop fast path
        r_start2 = client.post(
            "/api/palm_follow/start",
            json={"cam_id": "wrist_rgbd", "distance_m": 0.35, "move_to_home": False, "virtual_preview": False, "start_following": True},
        )
        assert r_start2.status_code == 200 and r_start2.json()["ok"] is True

        # Even with 600ms slow GPU detector.close(), /api/robot/estop MUST latch L0 and return < 0.30s!
        t0 = time.monotonic()
        r_estop = client.post("/api/robot/estop")
        dt_estop = time.monotonic() - t0
        assert r_estop.status_code == 200
        assert r_estop.json()["safety"]["estop_latched"] is True
        assert dt_estop < 0.30, f"E-Stop took {dt_estop:.3f}s (blocked on vision teardown)"
        assert ctx.palm_v14.status_dict()["active"] is False
        # Background vision thread finishes closing GPU detector cleanly on its own thread
        assert closed_evt.wait(timeout=2.0) is True
    finally:
        ctx.stop()


def test_conversational_home_gripper_handeye_wizards_and_persistence(tmp_path: Path) -> None:
    import shutil
    import yaml

    prof_copy = tmp_path / "test_profile.yaml"
    shutil.copyfile(_profile_path(), prof_copy)

    tag = uuid.uuid4().hex[:6]
    ctx = ReBotGatewayContext(
        prof_copy,
        backend="mock",
        mock_sensors=True,
        embedded=True,
        enable_evdev=False,
        persist_profile_changes=True,
        recordings_dir=tmp_path / "mcap",
        shm_prefix=f"t_wiz_{tag}",
        socket_path=tmp_path / f"rt_wiz_{tag}.sock",
    )
    ctx.start()
    try:
        client = TestClient(create_gateway_app(ctx))

        # ── 1. HOME Setup Wizard + Save + Live Sync + Persistence ──
        r_home_wiz = client.post("/api/agent/chat", json={"message": "我要设置home位置", "execution_mode": "SIM_RUN"})
        assert r_home_wiz.status_code == 200
        home_body = r_home_wiz.json()
        assert home_body["reflex_action"] == "calib_home_wizard"
        assert home_body["approval_card"]["card_type"] == "CalibrationWizardCard"
        assert "home_save_current" in home_body["approval_card"]["actions"]

        new_q = [0.15, 0.42, 0.48, 0.05, -0.08, 0.02]
        ctx.bridge.stream_joint_trajectory(
            [new_q],
            holder="test_setup",
            max_speed_rad_s=0.6,
            wait_for_arrival=True,
            arrival_tol_rad=0.02,
            wait_in_mock=True,
        )
        r_home_save = client.post("/api/agent/chat", json={"message": "保存当前位置为home", "execution_mode": "SIM_RUN"})
        assert r_home_save.status_code == 200 and r_home_save.json()["reflex_action"] == "calib_home_saved"
        saved_q = r_home_save.json()["extra"]["home_joints_rad"]
        assert max(abs(a - b) for a, b in zip(saved_q, new_q)) < 0.05
        assert r_home_save.json()["extra"]["profile_persisted"] is True

        persisted_raw = yaml.safe_load(prof_copy.read_text(encoding="utf-8"))
        assert persisted_raw["robots"][0]["home_joints_rad"] == saved_q
        ctx.twin_v15.reset_home()
        assert np.allclose(ctx.twin_v15._home_q, saved_q, atol=1e-4)
        assert client.post("/api/calib/home/move", json={"speed_deg_s": 25.0}).json()["ok"] is True

        # ── 2. Gripper Setup Wizard + Validation + L0 ee_adapter Sync ──
        r_grip_wiz = client.post("/api/agent/chat", json={"message": "我要设置夹爪开合", "execution_mode": "SIM_RUN"})
        assert r_grip_wiz.status_code == 200
        grip_body = r_grip_wiz.json()
        assert grip_body["reflex_action"] == "calib_gripper_wizard"
        assert "gripper_mark_closed" in grip_body["approval_card"]["actions"]

        # Reject inverted range with HTTP 400
        assert client.post("/api/calib/gripper/save", json={"closed_deg": 200.0, "open_deg": 100.0}).status_code == 400

        assert client.post("/api/calib/gripper/jog", json={"target_deg": 14.0}).status_code == 200
        assert client.post("/api/agent/chat", json={"message": "记录夹爪闭合", "execution_mode": "SIM_RUN"}).json()["reflex_action"] == "calib_gripper_marked_closed"
        assert client.post("/api/calib/gripper/jog", json={"target_deg": 262.0}).status_code == 200
        assert client.post("/api/agent/chat", json={"message": "记录夹爪张开", "execution_mode": "SIM_RUN"}).json()["reflex_action"] == "calib_gripper_marked_open"

        r_grip_save = client.post("/api/agent/chat", json={"message": "保存夹爪设置", "execution_mode": "SIM_RUN"})
        assert r_grip_save.status_code == 200 and r_grip_save.json()["reflex_action"] == "calib_gripper_saved"
        assert abs(r_grip_save.json()["extra"]["closed_deg"] - 14.0) < 2.0
        assert abs(r_grip_save.json()["extra"]["open_deg"] - 262.0) < 2.0
        assert ctx.bridge.rt_daemon is not None
        assert abs(ctx.bridge.rt_daemon.ee_adapter.closed_deg - r_grip_save.json()["extra"]["closed_deg"]) < 1e-4
        assert abs(ctx.bridge.rt_daemon.ee_adapter.open_deg - r_grip_save.json()["extra"]["open_deg"]) < 1e-4
        assert ctx.profile.primary_robot().calibration_status.gripper_stale is False

        # ── 3. Interactive 3-Stage Hand-Eye Wizard (and Auto Hand-Eye Preserved) ──
        r_he_s1 = client.post("/api/agent/chat", json={"message": "我要做摄像头手眼标定", "execution_mode": "SIM_RUN"})
        assert r_he_s1.status_code == 200
        assert r_he_s1.json()["reflex_action"] == "calib_handeye_confirm_camera"

        r_he_s2 = client.post("/api/agent/chat", json={"message": "确认使用 wrist_rgbd", "execution_mode": "SIM_RUN"})
        assert r_he_s2.status_code == 200
        assert r_he_s2.json()["reflex_action"] == "calib_handeye_confirm_mode"

        r_he_wiz = client.post("/api/agent/chat", json={"message": "眼在手上", "execution_mode": "SIM_RUN"})
        assert r_he_wiz.status_code == 200
        he_body = r_he_wiz.json()
        assert he_body["reflex_action"] == "calib_handeye_wizard"
        assert "handeye_capture_sample" in he_body["approval_card"]["actions"]
        assert "handeye_start_auto" in he_body["approval_card"]["actions"]
        assert "40 cm" in he_body["reply"] or "40cm" in he_body["reply"]

        for _ in range(4):
            r_s = client.post("/api/agent/chat", json={"message": "采集手眼样本", "execution_mode": "SIM_RUN"})
            assert r_s.status_code == 200 and r_s.json()["reflex_action"] == "calib_handeye_sampled"

        r_solve = client.post("/api/agent/chat", json={"message": "求解手眼标定", "execution_mode": "SIM_RUN"})
        assert r_solve.status_code == 200 and r_solve.json()["reflex_action"] == "calib_handeye_solved"
        assert r_solve.json()["extra"]["calibrated"] is True

        r_clr = client.post("/api/agent/chat", json={"message": "清空手眼样本", "execution_mode": "SIM_RUN"})
        assert r_clr.status_code == 200 and r_clr.json()["reflex_action"] == "calib_handeye_cleared"

        # Existing auto-handeye intent must continue routing to calibration.auto_handeye
        r_auto_he = client.post("/api/agent/chat", json={"message": "自动手眼标定", "execution_mode": "REAL_DRY_RUN"})
        assert r_auto_he.status_code == 200
        assert r_auto_he.json()["matched_skill"] == "auto_handeye_calibration"
        assert any(n["plugin"] == "calibration.auto_handeye" for n in r_auto_he.json()["proposed_graph"]["nodes"])
    finally:
        ctx.stop()


def test_dynamic_camera_model_detection_and_contextual_palm_guide(tmp_path: Path, monkeypatch: Any) -> None:
    from rebot_sensor_daemon import DetectedUsbCamera
    import rebot_sensor_daemon.camera_discovery as cam_disc_mod

    tag = uuid.uuid4().hex[:6]
    ctx = ReBotGatewayContext(
        _profile_path(),
        backend="mock",
        mock_sensors=True,
        embedded=True,
        enable_evdev=False,
        recordings_dir=tmp_path / "mcap",
        shm_prefix=f"t_cam_{tag}",
        socket_path=tmp_path / f"rt_cam_{tag}.sock",
    )
    ctx.start()
    try:
        client = TestClient(create_gateway_app(ctx))

        # 1. Mock mode must report simulated camera cleanly (never falsely claim physical Gemini 305)
        r_mock_cam = client.post("/api/agent/chat", json={"message": "当前相机型号是什么？", "execution_mode": "SIM_RUN"})
        assert r_mock_cam.status_code == 200
        mock_body = r_mock_cam.json()
        assert mock_body["reflex_action"] == "camera_model_query"
        assert "模拟深度相机" in mock_body["reply"]
        assert "Gemini 305" not in mock_body["reply"]

        # 2. Simulate live Orbbec Gemini 2 (2bc5:0670) hardware on the default b601_rs_gemini305_soft_tactile profile
        gemini2_usb = [
            DetectedUsbCamera(
                hardware_id="usb:2bc5:0670:4-2",
                device="/dev/video2",
                video_nodes=["/dev/video2"],
                product_name="Orbbec Gemini 2",
                manufacturer="Orbbec(R)",
                vendor_id="2bc5",
                product_id="0670",
                serial="AY6B95F002P",
                usb_port="4-2",
                kind="rgbd",
                has_depth=True,
                recommended_driver="orbbec_gemini2",
                display_label="Orbbec Gemini 2 [RGB-D · /dev/video2 · USB 4-2 · SN:AY6B95F002P]",
            )
        ]
        monkeypatch.setattr(cam_disc_mod, "scan_usb_cameras", lambda **kw: gemini2_usb)
        import rebot_sensor_daemon as sd_mod
        monkeypatch.setattr(sd_mod, "scan_usb_cameras", lambda **kw: gemini2_usb)
        monkeypatch.setattr(ctx.bridge, "mock_sensors", False)
        monkeypatch.setattr(
            ctx.bridge,
            "get_camera_hardware_info",
            lambda: {
                "wrist_rgbd": {
                    "detected_model": "Orbbec Gemini 2",
                    "detected_driver": "orbbec_gemini2",
                    "vendor_id": "2bc5",
                    "product_id": "0670",
                    "serial": "AY6B95F002P",
                    "usb_port": "4-2",
                    "device": "/dev/video2",
                    "has_depth": True,
                    "is_mock": False,
                }
            },
        )

        # /api/state cameras must expose live product_name and has_depth=True for orbbec_gemini2
        st = client.get("/api/state").json()
        wrist_st = next(c for c in st["cameras"] if c["cam_id"] == "wrist_rgbd")
        assert wrist_st["product_name"] == "Orbbec Gemini 2"
        assert wrist_st["driver"] == "orbbec_gemini2"
        assert wrist_st["has_depth"] is True

        # Camera identification question returns Orbbec Gemini 2, NOT Gemini 305
        r_cam = client.post("/api/agent/chat", json={"message": "我现在连接的是什么相机？", "execution_mode": "REAL_STEP"})
        assert r_cam.status_code == 200
        cam_body = r_cam.json()
        assert cam_body["reflex_action"] == "camera_model_query"
        assert "Orbbec Gemini 2" in cam_body["reply"]
        assert "Gemini 305" not in cam_body["reply"]

        # Read-only palm tracking project guide question
        r_guide = client.post("/api/agent/chat", json={"message": "手掌追踪项目怎么用？", "execution_mode": "REAL_STEP"})
        assert r_guide.status_code == 200
        guide_body = r_guide.json()
        assert guide_body["reflex_action"] == "palm_follow_v14_guide"
        assert guide_body["proposed_graph"] is None
        assert "项目简介" in guide_body["reply"]
        assert "使用步骤" in guide_body["reply"]
        assert "Space" in guide_body["reply"]
        assert "Orbbec Gemini 2" in guide_body["reply"]
        assert "Gemini 305" not in guide_body["reply"]

        # Palm tracking launch intent includes intro + steps + Orbbec Gemini 2 + ApprovalCard
        r_palm = client.post("/api/agent/chat", json={"message": "我想做机械臂追踪手掌项目", "execution_mode": "REAL_STEP"})
        assert r_palm.status_code == 200
        palm_body = r_palm.json()
        assert palm_body["reflex_action"] == "palm_follow_v14_proposed"
        assert "项目简介" in palm_body["reply"]
        assert "使用步骤" in palm_body["reply"]
        assert "Space" in palm_body["reply"]
        assert "Orbbec Gemini 2" in palm_body["reply"]
        assert "Gemini 305" not in palm_body["reply"]
        assert palm_body["approval_card"] is not None
        assert palm_body["proposed_graph"] is not None
    finally:
        ctx.stop()


def test_video_renderer_draws_mediapipe_green_hand_skeleton() -> None:
    import cv2
    from rebot_gateway.video_renderer import MultiStreamVideoRenderer

    blank_bgr = np.zeros((360, 640, 3), dtype=np.uint8)
    landmarks_norm = [(0.50 + 0.01 * (i % 5), 0.45 + 0.02 * (i // 5)) for i in range(21)]
    overlay = {
        "active": True,
        "cam_id": "wrist_rgbd",
        "img_w": 640,
        "img_h": 360,
        "desired_uv": (320, 180),
        "landmarks_norm": landmarks_norm,
        "palm_uv": (330.0, 180.0),
        "palm_lost": 0,
        "xyz_cam": (0.012, -0.008, 0.35),
        "pinch_pts": ((318, 172), (346, 178)),
        "pinch_px": 28.6,
        "pinch_frozen": False,
        "fsm_mode": "TRACK",
        "following": True,
        "error_norm_m": 0.014,
    }
    drawn = MultiStreamVideoRenderer._draw_palm_mediapipe_overlay(blank_bgr, overlay)
    assert np.all(blank_bgr == 0), "Source image must not be mutated in place"
    green_mask = (drawn[:, :, 1] > 180) & (drawn[:, :, 1].astype(np.int16) - drawn[:, :, 2].astype(np.int16) > 80)
    assert int(np.count_nonzero(green_mask)) >= 120

    # Also verify get_camera_jpeg() applies overlay when active and leaves clean frame when None
    belief = BeliefStore()

    class _CamStubBridge:
        mock_sensors = True

        def read_camera(self, cam_id: str, max_age_s: Any = None) -> Any:
            return (np.zeros((360, 640, 3), dtype=np.uint8), None, None)

        def read_tactile(self) -> Any:
            return None

    active_ov: dict[str, Any] = {"val": overlay}
    renderer = MultiStreamVideoRenderer(
        _CamStubBridge(),  # type: ignore[arg-type]
        belief,
        palm_overlay_getter=lambda cid: active_ov["val"] if cid == "wrist_rgbd" else None,
    )
    jpg_with_ov = renderer.get_camera_jpeg("wrist_rgbd")
    arr_with_ov = cv2.imdecode(np.frombuffer(jpg_with_ov, dtype=np.uint8), cv2.IMREAD_COLOR)
    assert arr_with_ov is not None
    green_ov = (arr_with_ov[:, :, 1] > 170) & (arr_with_ov[:, :, 1].astype(np.int16) - arr_with_ov[:, :, 2].astype(np.int16) > 70)
    assert int(np.count_nonzero(green_ov)) >= 80

    active_ov["val"] = None
    jpg_clean = renderer.get_camera_jpeg("wrist_rgbd")
    arr_clean = cv2.imdecode(np.frombuffer(jpg_clean, dtype=np.uint8), cv2.IMREAD_COLOR)
    assert arr_clean is not None
    assert int(np.max(arr_clean)) <= 5
