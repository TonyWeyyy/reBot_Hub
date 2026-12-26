"""Comprehensive unit & integration tests for interactive drag-teaching, named paths & Agent replay."""

from __future__ import annotations

import threading
import time
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from rebot_contracts import ControlMode, ExecutionMode, load_profile
from rebot_core import (
    BeliefStore,
    HubRuntimeBridge,
    KinestheticTeachManager,
    TaughtPathFile,
    TaughtPathFrame,
    TaughtPathMeta,
    TeachEvdevKeyListener,
    TeachPathStore,
    sanitize_path_name,
)
from rebot_gateway.app import ReBotGatewayContext, create_gateway_app
from rebot_mlops import MLOpsManager
from rebot_rt_daemon.daemon import ReBotRTDaemon


def _profile_path() -> Path:
    from rebot_contracts import get_hub_root

    return get_hub_root() / "configs" / "profiles" / "b601_rs_workstation.yaml"


def _make_profile():
    return load_profile(_profile_path())


def _make_mock_teach(tmp_path: Path, *, enable_evdev: bool = False, backend: str = "mock"):
    profile = _make_profile()
    belief = BeliefStore(profile.primary_robot().robot_id)
    tag = str(time.time_ns())
    rt = ReBotRTDaemon(
        profile,
        backend_override=backend,
        enable_keyboard_evdev=False,
        shm_prefix=f"t_kt_{tag}",
        socket_path=tmp_path / f"rt_kt_{tag}.sock",
    )
    rt.start()
    bridge = HubRuntimeBridge(profile, belief, backend=backend)
    bridge.rt_daemon = rt
    mlops = MLOpsManager(vram=None, datasets_root=tmp_path / "datasets")
    teach = KinestheticTeachManager(
        bridge,
        belief,
        mlops,
        paths_dir=tmp_path / "teach_paths",
        enable_evdev=enable_evdev,
        teach_config={"gripper_dwell_s": 0.25, "default_fps": 20.0},
        device_paths=[],
    )
    return rt, bridge, belief, mlops, teach


def test_teach_path_store_unicode_atomic_conflict_and_fuzzy_lookup(tmp_path: Path) -> None:
    store = TeachPathStore(tmp_path / "teach_paths")

    assert sanitize_path_name("  倒水路径_01  ") == "倒水路径_01"
    assert sanitize_path_name("pick_cup.json") == "pick_cup"
    for bad in ("", "   ", "../evil", "a/b", "a\\b", "..", ".", "bad\x00name", "bad\nname"):
        with pytest.raises(ValueError):
            sanitize_path_name(bad)

    frames = [
        TaughtPathFrame(t_rel_s=0.0, q_act_rad=[0.0, 0.1, 0.2, 0.0, 0.0, 0.0], tcp_pos_m=[0.2, 0.0, 0.1], gripper_deg=260.0),
        TaughtPathFrame(t_rel_s=0.5, q_act_rad=[0.1, 0.2, 0.3, 0.0, 0.0, 0.0], tcp_pos_m=[0.22, 0.02, 0.12], gripper_deg=20.0, event="gripper_close"),
    ]
    pf = TaughtPathFile(meta=TaughtPathMeta(name="倒水路径", filename="倒水路径.json", gripper_toggle_count=1), frames=frames)
    meta, fpath = store.save_path(pf, overwrite=False)
    assert fpath.is_file()
    assert fpath == (tmp_path / "teach_paths" / "倒水路径.json").resolve()
    assert meta.frame_count == 2
    assert meta.duration_s == 0.5

    # Duplicate conflict without overwrite
    with pytest.raises(FileExistsError):
        store.save_path(pf, overwrite=False)

    # Overwrite works and keeps created_ts
    pf2 = pf.model_copy(update={"frames": frames + [TaughtPathFrame(t_rel_s=1.0, q_act_rad=[0.2, 0.2, 0.3, 0.0, 0.0, 0.0], gripper_deg=20.0)]})
    meta2, _ = store.save_path(pf2, overwrite=True)
    assert meta2.frame_count == 3
    assert meta2.created_ts == meta.created_ts

    # Exact & fuzzy matching
    assert [m.name for m in store.find_paths("倒水路径")] == ["倒水路径"]
    assert [m.name for m in store.find_paths("倒水")] == ["倒水路径"]
    assert store.find_paths("不存在的路径") == []

    # Delete
    assert store.delete_path("倒水路径") is True
    assert store.delete_path("倒水路径") is False


def test_evdev_listener_inject_key_modes_and_clean_stop() -> None:
    events: list[tuple[str, str]] = []
    listener = TeachEvdevKeyListener(device_paths=[])
    listener.start(lambda act, src: events.append((act, src)), mode="teach")
    assert listener.inject_key("KEY_SPACE", pressed=True) is True
    assert listener.inject_key("KEY_SPACE", pressed=False) is False  # key-up ignored
    assert listener.inject_key("KEY_G", pressed=True) is True
    assert listener.inject_key("KEY_ENTER", pressed=True) is True
    assert [a for a, _ in events] == ["toggle", "gripper", "finish"]

    # After stop(), no further keys are dispatched
    listener.stop()
    assert listener.inject_key("KEY_SPACE", pressed=True) is False

    # Replay mode maps Space & Esc
    events.clear()
    listener.start(lambda act, src: events.append((act, src)), mode="replay")
    assert listener.inject_key("KEY_SPACE", pressed=True) is True
    assert listener.inject_key("KEY_ESC", pressed=True) is True
    assert listener.inject_key("KEY_G", pressed=True) is False
    assert [a for a, _ in events] == ["replay_toggle_pause", "replay_stop"]
    listener.stop()


def test_evdev_discovery_failure_is_reported(monkeypatch: pytest.MonkeyPatch) -> None:
    import rebot_core.teach_keyboard as keyboard

    class BrokenEvdev:
        @staticmethod
        def list_devices():
            raise PermissionError("input access denied")

    monkeypatch.setattr(keyboard, "evdev", BrokenEvdev)
    monkeypatch.setattr(keyboard, "ecodes", object())
    listener = TeachEvdevKeyListener()
    try:
        result = listener.start(lambda *_: None)
        assert not result["evdev_active"]
        assert "input access denied" in str(result["error"])
    finally:
        listener.stop()


def test_teach_rejects_other_controller_and_missing_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rt, bridge, _belief, _mlops, teach = _make_mock_teach(tmp_path)
    try:
        rt.enable_motors()
        lease = rt.acquire_lease("other_controller", ControlMode.FREE_TEACH)
        with pytest.raises(RuntimeError, match="其他拖动控制器"):
            teach.open_session()
        assert rt.get_safety_status().active_lease.lease_id == lease.lease_id
        rt.release_lease(lease.lease_id)
        teach.path_store.save_path(TaughtPathFile(
            meta=TaughtPathMeta(name="测试", filename="测试.json"),
            frames=[TaughtPathFrame(t_rel_s=0.0, q_act_rad=[0.0] * 6)],
        ))
        monkeypatch.setattr(teach, "_replay_model", lambda: (None, "model unavailable"))
        assert not teach.inspect_replay_plan("测试")["right_wall_ok"]
        assert teach.replay_named_path("测试")["error"] == "model_unavailable"
    finally:
        teach.on_estop()
        rt.stop()


def test_rt_daemon_set_gripper_target_in_free_teach_and_hold_gravity(tmp_path: Path) -> None:
    profile = _make_profile()
    tag = str(time.time_ns())
    rt = ReBotRTDaemon(
        profile,
        backend_override="mock",
        enable_keyboard_evdev=False,
        shm_prefix=f"t_grip_{tag}",
        socket_path=tmp_path / f"rt_grip_{tag}.sock",
    )
    rt.start()
    try:
        # Rejects when motors disabled
        with pytest.raises(RuntimeError, match="motors_disabled"):
            rt.set_gripper_target(50.0)

        rt.enable_motors()
        ee = profile.primary_robot().end_effector
        # Works in HOLD_GRAVITY
        res_h = rt.set_gripper_target(ee.closed_deg - 10.0)
        assert res_h["ok"] is True
        assert res_h["target_deg"] == round(ee.closed_deg, 2)  # clamped

        # Enter FREE_TEACH and ensure set_gripper_target does NOT drop the FREE_TEACH lease
        lease = rt.acquire_lease("kinesthetic_teach", ControlMode.FREE_TEACH)
        res_ft = rt.set_gripper_target(ee.open_deg)
        assert res_ft["ok"] is True
        time.sleep(0.15)
        sf = rt.get_safety_status()
        assert sf.active_mode == ControlMode.FREE_TEACH
        assert sf.active_lease.lease_id == lease.lease_id

        # Rejects when E-Stop latched
        rt.trigger_estop("unit_test")
        with pytest.raises(RuntimeError, match="estop_or_m6_latched"):
            rt.set_gripper_target(ee.closed_deg)
    finally:
        rt.stop()


def test_kinesthetic_teach_state_machine_debounce_gripper_dwell_and_replay(tmp_path: Path) -> None:
    rt, bridge, belief, mlops, teach = _make_mock_teach(tmp_path, enable_evdev=True)
    try:
        # 1. Opens in locked 'armed' state (HOLD_GRAVITY, NOT FREE_TEACH)
        st = teach.open_session()
        assert st["state"] == "armed"
        assert bridge.get_safety_status().active_mode != ControlMode.FREE_TEACH

        # 2. Space -> recording (FREE_TEACH); immediate duplicate cross-source press is debounced!
        r1 = teach.toggle_drag_pause(source="evdev:/dev/input/event0")
        assert r1["transition"] == "armed->recording"
        assert teach.status_dict()["state"] == "recording"
        assert bridge.get_safety_status().active_mode == ControlMode.FREE_TEACH
        r_dup = teach.toggle_drag_pause(source="web_ui")
        assert r_dup.get("debounced") is True
        assert teach.status_dict()["state"] == "recording"

        time.sleep(0.22)

        # 3. Space (after debounce) -> paused (HOLD_GRAVITY)
        time.sleep(0.32)
        r2 = teach.toggle_drag_pause(source="web_ui")
        assert r2["transition"] == "recording->paused"
        assert teach.status_dict()["state"] == "paused"
        assert bridge.get_safety_status().active_mode == ControlMode.HOLD_GRAVITY
        frames_before_g = teach.status_dict()["frames_recorded"]
        dur_before_g = teach.status_dict()["duration_s"]

        # 4. G during pause records ~0.25s in-place gripper dwell frames
        rg = teach.toggle_gripper(source="web_ui")
        assert rg["ok"] is True
        assert rg["action"] in ("gripper_close", "gripper_open")
        time.sleep(0.35)
        st_after_g = teach.status_dict()
        assert st_after_g["frames_recorded"] > frames_before_g
        assert st_after_g["duration_s"] > dur_before_g
        assert st_after_g["gripper_events"] == 1

        # 5. Space -> resume recording seamlessly
        time.sleep(0.32)
        r3 = teach.toggle_drag_pause(source="evdev:/dev/input/event0")
        assert r3["transition"] == "paused->recording"
        assert teach.status_dict()["segment_count"] == 2
        time.sleep(0.18)

        # 6. Enter -> naming (locks arm & stops evdev listener immediately)
        rf = teach.finish_session(source="web_ui")
        assert rf["ok"] is True
        assert rf["needs_name"] is True
        assert teach.status_dict()["state"] == "naming"
        assert teach._key_listener.active is False
        assert bridge.get_safety_status().active_mode == ControlMode.HOLD_GRAVITY

        # 7. Save named path & verify duplicate conflict keeps naming state intact
        rs = teach.save_named_path("抓取测试", overwrite=False)
        assert rs["ok"] is True
        assert Path(rs["file_path"]).is_file()
        assert rs["canonical_episode_id"] != ""
        assert teach.status_dict()["state"] == "idle"
        assert len(mlops.store.list_episodes()) >= 1

        # Check event-preserving resampling kept the gripper toggle event
        pfile = teach.path_store.load_path("抓取测试")
        assert any(f.event in ("gripper_close", "gripper_open") for f in pfile.frames)
        wpts, grips, _tcps, _ts = teach._resample_for_replay(pfile.frames, target_dt_s=10.0)
        assert len(wpts) >= 3
        assert max(grips) - min(grips) > 10.0

        # 8. Preview & Dry-Run replay & live replay
        prev = teach.inspect_replay_plan("抓取")
        assert prev["ok"] is True
        assert prev["path"]["name"] == "抓取测试"

        dry = teach.replay_named_path("抓取测试", execution_mode=ExecutionMode.REAL_DRY_RUN)
        assert dry["ok"] is True
        assert dry["dry_run"] is True

        rep = teach.replay_named_path("抓取测试", execution_mode=ExecutionMode.SIM_RUN, background=False)
        assert rep["ok"] is True
        assert teach.status_dict()["state"] == "idle"

        # 9. Test pause/resume/stop on background replay
        bg = teach.replay_named_path("抓取测试", execution_mode=ExecutionMode.SIM_RUN, background=True)
        assert bg["ok"] is True
        assert bg["started"] is True
        p_res = teach.toggle_replay_pause(source="web_ui")
        assert p_res["ok"] is True
        assert p_res["paused"] is True
        stop_res = teach.stop_replay(source="web_ui")
        assert stop_res["ok"] is True
        assert teach.status_dict()["state"] == "idle"

        # 10. Duplicate name conflict keeps naming draft intact until overwrite=True
        teach.open_session()
        teach.toggle_drag_pause(source="web_ui")
        time.sleep(0.16)
        teach.finish_session(source="web_ui")
        dup = teach.save_named_path("抓取测试", overwrite=False)
        assert dup["ok"] is False
        assert dup["error"] == "name_exists"
        assert teach.status_dict()["state"] == "naming"
        ov = teach.save_named_path("抓取测试", overwrite=True)
        assert ov["ok"] is True
        assert teach.status_dict()["state"] == "idle"

        # 11. Real backend safety check refuses SIM_RUN
        teach.bridge.backend_name = "real"
        blocked = teach.replay_named_path("抓取测试", execution_mode=ExecutionMode.SIM_RUN)
        assert blocked["ok"] is False
        assert blocked["error"] == "sim_run_forbidden_on_real_backend"
        teach.bridge.backend_name = "mock"
    finally:
        teach.on_estop()
        rt.stop()


def test_gateway_and_agent_interactive_teach_named_path_flow(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("REBOT_ASSETS_ROOT", str(tmp_path))
    tag = str(time.time_ns())
    ctx = ReBotGatewayContext(
        _profile_path(),
        backend="mock",
        mock_sensors=True,
        embedded=True,
        enable_evdev=False,
        port=8080,
        recordings_dir=tmp_path / "mcap",
        datasets_root=tmp_path / "datasets",
        rl_checkpoints_root=tmp_path / "rl",
        shm_prefix=f"t_ktgw_{tag}",
        socket_path=tmp_path / f"rt_ktgw_{tag}.sock",
    )
    ctx.voice.tts.enabled = False
    ctx.llm_router.active_backend = "mock"
    ctx.teach.path_store = TeachPathStore(tmp_path / "teach_paths")
    ctx.teach._default_enable_evdev = False
    ctx.start()
    try:
        time.sleep(0.15)
        app = create_gateway_app(ctx)
        client = TestClient(app)

        # Start via Agent chat -> armed + TeachPathCard
        r_start = client.post("/api/agent/chat", json={"message": "开始拖动示教", "execution_mode": "SIM_RUN"}).json()
        assert r_start["reflex_action"] == "teach_start"
        assert r_start["approval_card"]["card_type"] == "TeachPathCard"
        assert ctx.teach.status_dict()["state"] == "armed"

        # Toggle via REST API -> recording -> finish -> naming
        assert client.post("/api/teach/session/toggle", json={"source": "web_ui"}).json()["ok"] is True
        time.sleep(0.18)
        assert client.post("/api/teach/session/gripper", json={"source": "web_ui"}).json()["ok"] is True
        time.sleep(0.10)
        r_fin = client.post("/api/teach/session/finish", json={"source": "web_ui"}).json()
        assert r_fin["ok"] is True and r_fin["needs_name"] is True

        # Name via Agent chat
        r_save = client.post("/api/agent/chat", json={"message": "命名为 倒水路径", "execution_mode": "SIM_RUN"}).json()
        assert r_save["reflex_action"] == "teach_save"
        assert (tmp_path / "teach_paths" / "倒水路径.json").is_file()

        # List via REST & Agent
        paths = client.get("/api/teach/paths").json()
        assert any(p["name"] == "倒水路径" for p in paths["paths"])
        r_list = client.post("/api/agent/chat", json={"message": "查看示教路径", "execution_mode": "SIM_RUN"}).json()
        assert r_list["reflex_action"] == "teach_list"
        assert "倒水路径" in r_list["reply"]

        # Propose replay via Agent -> TeachPathCard -> verbal approve
        r_prop = client.post("/api/agent/chat", json={"message": "运行示教路径 倒水", "execution_mode": "SIM_RUN"}).json()
        assert r_prop["reflex_action"] == "teach_replay_proposed"
        assert r_prop["approval_card"]["card_type"] == "TeachPathCard"

        r_ok = client.post("/api/agent/chat", json={"message": "确认执行", "execution_mode": "SIM_RUN"}).json()
        assert r_ok["reflex_action"] == "teach_replay"

        def proposal():
            response = client.post("/api/agent/chat", json={
                "message": "把倒水路径再跑一遍", "execution_mode": "SIM_RUN",
            }).json()
            return response["approval_card"]["card_id"]

        first = proposal()
        second = proposal()
        assert not client.post(f"/api/teach/approvals/{first}/cancel").json()["ok"]
        assert ctx.agent.pending_teach_replay["card_id"] == second
        assert client.post(f"/api/teach/approvals/{second}/cancel").json()["ok"]
        assert ctx.agent.pending_teach_replay is None
        run = {"name": "倒水路径", "card_id": second, "execution_mode": "SIM_RUN"}
        assert client.post("/api/teach/paths/replay", json=run).json()["error"] == "approval_expired"
        run["card_id"] = proposal()
        old = ctx.teach.path_store.load_path("倒水路径")
        old.frames[-1].gripper_deg += 1
        ctx.teach.path_store.save_path(old, overwrite=True)
        assert client.post("/api/teach/paths/replay", json=run).json()["error"] == "path_changed"
        run["card_id"] = proposal()
        assert client.post("/api/teach/paths/replay", json=run).json()["ok"]
        assert ctx.agent.pending_teach_replay is None
        ctx.teach.stop_replay()
        proposal()
        assert client.post("/api/robot/estop").json()["ok"]
        assert ctx.agent.pending_teach_replay is None

        # Delete via REST
        assert client.delete("/api/teach/paths/倒水路径").json()["ok"] is True
    finally:
        ctx.stop()

def test_draft_and_lease_survive_conflicting_requests(tmp_path: Path, monkeypatch) -> None:
    rt, bridge, _, _, teach = _make_mock_teach(tmp_path)
    try:
        teach.open_session()
        teach.toggle_drag_pause()
        time.sleep(0.12)
        with monkeypatch.context() as patch:
            def failed_release(_lease_id):
                raise RuntimeError("release failed")
            patch.setattr(bridge, "release_motion_lease", failed_release)
            with pytest.raises(RuntimeError, match="release failed"):
                teach.finish_session()
            assert teach.status_dict()["state"] == "recording"
            assert rt.get_safety_status().active_mode == ControlMode.FREE_TEACH
        time.sleep(0.32)
        assert teach.finish_session()["needs_name"]
        for fn in (teach.open_session, teach.start, teach.stop_and_save):
            with pytest.raises(RuntimeError):
                fn()
        assert not teach.replay_episode()["ok"]
        rt.trigger_estop("draft_test")
        teach.on_estop()
        assert teach.save_named_path("保留草稿")["ok"]
    finally:
        teach.on_estop()
        rt.stop()


def test_corrupt_paths_and_atomic_no_overwrite(tmp_path: Path) -> None:
    store = TeachPathStore(tmp_path)
    for q in ([0] * 5, [float("nan")] * 6, [float("inf")] * 6):
        with pytest.raises(ValueError):
            TaughtPathFrame(t_rel_s=0, q_act_rad=q)
    a = TaughtPathFrame(t_rel_s=1, q_act_rad=[0.] * 6)
    b = TaughtPathFrame(t_rel_s=0, q_act_rad=[0.] * 6)
    meta = TaughtPathMeta(name="轨迹", filename="轨迹.json")
    with pytest.raises(ValueError):
        TaughtPathFile(meta=meta, frames=[a, b])
    path = TaughtPathFile(meta=meta, frames=[b, a])
    barrier = threading.Barrier(2)
    saved = []
    def save():
        barrier.wait()
        try:
            store.save_path(path)
            saved.append(True)
        except FileExistsError:
            saved.append(False)
    writers = [threading.Thread(target=save) for _ in range(2)]
    for worker in writers:
        worker.start()
    for worker in writers:
        worker.join()
    assert sorted(saved) == [False, True]
    (tmp_path / "alias.json").symlink_to(tmp_path / "轨迹.json")
    with pytest.raises(ValueError):
        store.delete_path("alias")
    assert store.count_paths() == 1
    assert store.load_path("轨迹").meta.frame_count == 2


def test_mujoco_teach_and_replay_pause_watchdog(tmp_path: Path) -> None:
    pytest.importorskip("mujoco")
    rt, bridge, _, _, teach = _make_mock_teach(tmp_path, backend="mujoco")
    try:
        teach.open_session()
        time.sleep(.65)
        teach.toggle_drag_pause()
        time.sleep(.40)
        assert teach.toggle_drag_pause()["ok"]
        assert teach.toggle_gripper()["ok"]
        assert teach.finish_session()["needs_name"]
        assert teach.save_named_path("仿真示教")["ok"]
        assert teach.replay_named_path("仿真示教", execution_mode=ExecutionMode.REAL_DRY_RUN)["ok"]
        assert teach.replay_named_path("仿真示教", background=True)["started"]
        deadline = time.monotonic() + 4
        while teach.status_dict()["replay_step"] == 0 and time.monotonic() < deadline:
            time.sleep(.02)
        assert teach.toggle_replay_pause()["paused"]
        time.sleep(.1)
        step = teach.status_dict()["replay_step"]
        time.sleep(.35)
        assert step > 0 and teach.status_dict()["replay_step"] == step
        sf = bridge.get_safety_status()
        assert not sf.watchdog_tripped
        assert sf.motion_safety_scope == "teach_replay"
        assert not teach.toggle_replay_pause()["paused"]
        time.sleep(.1)
        assert teach.stop_replay()["stopped"]
        assert bridge.get_safety_status().active_mode == ControlMode.HOLD_GRAVITY
        assert teach.status_dict()["replay_error"] == "cancelled"
    finally:
        teach.shutdown()
        rt.stop()


def test_teach_rejects_invalid_joint_before_stream(tmp_path: Path, monkeypatch) -> None:
    rt, bridge, _, _, teach = _make_mock_teach(tmp_path)
    try:
        rt.enable_motors()
        teach.path_store.save_path(TaughtPathFile(
            meta=TaughtPathMeta(name="越界", filename="越界.json"),
            frames=[TaughtPathFrame(t_rel_s=0, q_act_rad=[4.0, 1.0, 0.5, 0., 0., 0.], gripper_deg=100)],
        ))
        def unexpected_stream(*args, **kwargs):
            pytest.fail("unsafe path reached the command stream")
        monkeypatch.setattr(bridge, "stream_joint_trajectory", unexpected_stream)
        preview = teach.inspect_replay_plan("越界")
        assert not preview["right_wall_ok"] and "关节" in preview["right_wall_error"]
        for mode in (ExecutionMode.REAL_DRY_RUN, ExecutionMode.SIM_RUN):
            result = teach.replay_named_path("越界", execution_mode=mode)
            assert not result["ok"] and "path_invalid" in result["error"]
        assert not rt.get_safety_status().active_lease.lease_id
    finally:
        teach.shutdown()
        rt.stop()


def test_teach_skills_plugins_and_rename_api(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("REBOT_ASSETS_ROOT", str(tmp_path))
    tag = str(time.time_ns())
    ctx = ReBotGatewayContext(
        _profile_path(),
        backend="mock",
        mock_sensors=True,
        embedded=True,
        enable_evdev=False,
        port=8080,
        recordings_dir=tmp_path / "mcap",
        datasets_root=tmp_path / "datasets",
        rl_checkpoints_root=tmp_path / "rl",
        shm_prefix=f"t_ktsk_{tag}",
        socket_path=tmp_path / f"rt_ktsk_{tag}.sock",
    )
    ctx.voice.tts.enabled = False
    ctx.llm_router.active_backend = "mock"
    ctx.teach.path_store = TeachPathStore(tmp_path / "teach_paths")
    ctx.teach._default_enable_evdev = False
    ctx.start()
    try:
        app = create_gateway_app(ctx)
        client = TestClient(app)

        # 1. Built-in skills & plugins registered under category '拖动示教'
        skills = client.get("/api/skills").json()["skills"]
        by_name = {s["name"]: s for s in skills}
        assert "kinesthetic_drag_teach" in by_name
        assert "teach_path_replay" in by_name
        assert by_name["kinesthetic_drag_teach"]["category"] == "拖动示教"
        assert by_name["teach_path_replay"]["category"] == "拖动示教"

        plugins = {p["id"] for p in client.get("/api/plugins").json()["plugins"]}
        assert "teach.drag_session" in plugins
        assert "teach.replay_path" in plugins

        # 2. Store rename + conflict + overwrite preserves created_ts & frames
        ctx.teach.path_store.save_path(
            TaughtPathFile(
                meta=TaughtPathMeta(name="原始路径", filename="原始路径.json", description="初始描述"),
                frames=[
                    TaughtPathFrame(t_rel_s=0.0, q_act_rad=[0.0] * 6),
                    TaughtPathFrame(t_rel_s=0.4, q_act_rad=[0.05, 0.0, 0.0, 0.0, 0.0, 0.0]),
                ],
            )
        )
        ctx.teach.path_store.save_path(
            TaughtPathFile(
                meta=TaughtPathMeta(name="已有路径", filename="已有路径.json"),
                frames=[TaughtPathFrame(t_rel_s=0.0, q_act_rad=[0.0] * 6)],
            )
        )
        old_meta = ctx.teach.path_store.load_path("原始路径").meta

        dup = client.patch("/api/teach/paths/原始路径", json={"new_name": "已有路径"}).json()
        assert dup["ok"] is False and dup["error"] == "name_exists"

        ren = client.patch(
            "/api/teach/paths/原始路径",
            json={"new_name": "重命名路径", "description": "新描述"},
        ).json()
        assert ren["ok"] is True
        assert ren["name"] == "重命名路径"
        assert not (tmp_path / "teach_paths" / "原始路径.json").exists()
        assert (tmp_path / "teach_paths" / "重命名路径.json").is_file()
        loaded = ctx.teach.path_store.load_path("重命名路径")
        assert loaded.meta.created_ts == old_meta.created_ts
        assert loaded.meta.description == "新描述"
        assert len(loaded.frames) == 2

        # 3. Task graph plugins execute via registry (open drag session -> finish/discard -> replay_path)
        from rebot_core import PluginExecutionContext

        p_ctx = PluginExecutionContext(
            bridge=ctx.bridge,
            belief=ctx.belief,
            profile=ctx.profile,
            vram=ctx.vram,
            execution_mode=ExecutionMode.REAL_DRY_RUN,
        )
        open_res = ctx.registry.execute_plugin("teach.drag_session", p_ctx, {"action": "open"})
        assert open_res.ok and open_res.data["state"] == "armed"
        disc_res = ctx.registry.execute_plugin("teach.drag_session", p_ctx, {"action": "discard"})
        assert disc_res.ok and ctx.teach.status_dict()["state"] == "idle"

        missing_res = ctx.registry.execute_plugin("teach.replay_path", p_ctx, {"path_name": ""})
        assert not missing_res.ok and missing_res.error == "missing_path_name"

        replay_res = ctx.registry.execute_plugin(
            "teach.replay_path",
            p_ctx,
            {"path_name": "重命名路径", "speed_scale": 0.75},
        )
        assert replay_res.ok and replay_res.data["dry_run"] is True
    finally:
        ctx.stop()
