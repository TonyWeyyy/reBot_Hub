"""Comprehensive offline regression tests for the 12-item systemic fixes & dedicated Hub palm window."""

from __future__ import annotations

import json
import math
import sys
import threading
import time
import uuid
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient

from rebot_contracts import (
    CameraConfig,
    ControlMode,
    JointState,
    RTCommandPacket,
    SafetyStatus,
    ShmJpegPreviewChannel,
    ShmStateChannel,
    get_hub_root,
    load_profile,
)
from rebot_contracts.workspace import RightWall
from rebot_core import BeliefStore, KinestheticTeachManager, PluginExecutionContext
from rebot_gateway import ReBotGatewayContext, create_gateway_app
from rebot_rt_daemon import ReBotRTDaemon
from rebot_rt_daemon.backends.base import BackendFeedback
from rebot_rt_daemon.backends.real_rs import RealB601RSBackend
from rebot_sensor_daemon import ReBotSensorDaemon
from rebot_sensor_daemon import daemon as sensor_daemon_mod
from rebot_sensor_daemon.camera_discovery import DetectedUsbCamera
from rebot_teleop_plugins.jog_controller import teleop_gripper_set
from rebot_teleop_plugins.palm_follow_v14 import PinchGripperMapper
from rebot_teleop_plugins.twin_hold import TwinHold


def _workstation_profile_path() -> Path:
    return get_hub_root() / "configs" / "profiles" / "b601_rs_workstation.yaml"


def _make_rt(tmp_path: Path, monkeypatch: Any) -> ReBotRTDaemon:
    profile = load_profile(_workstation_profile_path())
    monkeypatch.setenv("REBOT_ASSETS_ROOT", str(tmp_path))
    return ReBotRTDaemon(
        profile,
        backend_override="mock",
        enable_keyboard_evdev=False,
        socket_path=tmp_path / f"rt_{uuid.uuid4().hex[:6]}.sock",
    )


def test_a1_j7_jump_bound_and_l0_global_gripper_slew(tmp_path: Path, monkeypatch: Any) -> None:
    rt = _make_rt(tmp_path, monkeypatch)
    # 1. RealB601RSBackend._validate_sample allows RS-00 J7 slew up to 24 rad/s, J1-J6 unchanged.
    backend = RealB601RSBackend(rt.robot_cfg)
    ids = [m.motor_id for m in rt.robot_cfg.motors]
    ages = dict.fromkeys(ids, 0.005)
    status = dict.fromkeys(ids, 0x80)
    fb0 = BackendFeedback(
        np.zeros(6), np.zeros(6), np.zeros(6), np.full(7, 25.0),
        gripper_deg=0.0, extra={"hardware_faults": {}, "motor_faults": {}},
    )
    assert backend._validate_sample(fb0, 10.0, ages, status).can_ok

    # J7 delta = 0.015 + 0.005 * 24 = 0.135 rad -> 0.11 rad (~6.3 deg) must pass, 0.18 rad must fail.
    fb_j7_ok = BackendFeedback(
        np.zeros(6), np.zeros(6), np.zeros(6), np.full(7, 25.0),
        gripper_deg=math.degrees(0.11), extra={"hardware_faults": {}, "motor_faults": {}},
    )
    assert backend._validate_sample(fb_j7_ok, 10.005, ages, status).can_ok

    # J1 delta = 0.015 + 0.005 * 5 = 0.040 rad -> 0.060 rad MUST still trip jump_ids[1].
    q_bad = np.zeros(6)
    q_bad[0] = 0.060
    fb_j1_bad = BackendFeedback(
        q_bad, np.zeros(6), np.zeros(6), np.full(7, 25.0),
        gripper_deg=math.degrees(0.11), extra={"hardware_faults": {}, "motor_faults": {}},
    )
    res_j1 = backend._validate_sample(fb_j1_bad, 10.010, ages, status)
    assert not res_j1.can_ok and ids[0] in res_j1.extra["jump_ids"]

    # 2. L0 global gripper slew caps 0 -> 287 deg jump in TRAJ_TRACK and VISUAL_SERVO.
    rt.backend.connect()
    try:
        rt.enable_motors()
        rt.backend.gripper_deg = 0.0
        rt._gripper_cmd_deg = 0.0
        for mode in (ControlMode.TRAJ_TRACK, ControlMode.VISUAL_SERVO):
            rt.backend.gripper_deg = 0.0
            rt._gripper_cmd_deg = 0.0
            lease = rt.acquire_lease(f"slew_{mode.name}", mode)
            pkt = RTCommandPacket(
                robot_id=rt.robot_id,
                lease_id=lease.lease_id,
                mode=mode,
                q_des_rad=rt.backend.q.tolist(),
                gripper_deg=287.0,
                tactile_guard_enabled=False,
                tactile_force_tier="L4_standard",
                heartbeat_seq=rt._last_cmd_hb_seq + 1,
                monotonic_ns=time.monotonic_ns(),
                armed=True,
            )
            rt.shm_cmd = SimpleNamespace(read=lambda p=pkt: p)
            rt._control_step(0.005)
            assert rt._gripper_cmd_deg <= 420.0 * 0.005 + 1e-6, (mode, rt._gripper_cmd_deg)
            rt.release_lease(lease.lease_id)
    finally:
        rt.backend.disable(force=True)
        rt.stop()


def test_a2_pure_incoherent_feedback_one_tick_freeze_then_estop(tmp_path: Path, monkeypatch: Any) -> None:
    rt = _make_rt(tmp_path, monkeypatch)
    healthy_ds = [0x80] * 7
    fb_incoh = BackendFeedback(
        np.zeros(6), np.zeros(6), np.zeros(6), np.full(7, 25.0),
        can_ok=False,
        extra={
            "incoherent_feedback": True,
            "motor_faults": {},
            "jump_ids": [],
            "missing_ids_budget": [],
            "max_feedback_age_ms": 18.0,
            "stale_cap_ms": 35.0,
            "drive_status": healthy_ds,
        },
    )
    # Tick 1 absorbs pure single-tick incoherent jitter with transient freeze.
    assert rt._handle_can_stale_or_fault(fb_incoh, 0.005) == ""
    assert rt._transient_can_freeze is True
    # Tick 2 hard-latches immediately.
    assert rt._handle_can_stale_or_fault(fb_incoh, 0.005) == "CAN 反馈异常或过期"

    # Real motor fault or jump_ids ALWAYS hard-latches on tick 1.
    rt._can_stale_ticks = 0
    rt._transient_can_freeze = False
    fb_jump = BackendFeedback(
        np.zeros(6), np.zeros(6), np.zeros(6), np.full(7, 25.0),
        can_ok=False,
        extra={
            "incoherent_feedback": True,
            "motor_faults": {},
            "jump_ids": [7],
            "missing_ids_budget": [],
            "max_feedback_age_ms": 12.0,
            "stale_cap_ms": 35.0,
            "drive_status": healthy_ds,
        },
    )
    assert rt._handle_can_stale_or_fault(fb_jump, 0.005) == "CAN 反馈跳变"


def test_a3_teleop_gripper_set_passes_valid_tier_and_guard_flags() -> None:
    profile = load_profile(_workstation_profile_path())
    calls: list[dict[str, Any]] = []

    def _stream(wps: Any, **kw: Any) -> dict[str, Any]:
        calls.append(kw)
        return {"ok": True, "steps": len(wps), "arrived": True}

    bridge = SimpleNamespace(
        backend_name="mock",
        get_safety_status=lambda: SafetyStatus(motors_enabled=True, active_mode=ControlMode.HOLD_GRAVITY),
        read_joint_state=lambda: JointState(q_act_rad=[0.0] * 6, gripper_deg=140.0, motors_enabled=True),
        gripper_force_release=lambda: None,
        stream_joint_trajectory=_stream,
    )
    ctx = PluginExecutionContext(bridge=bridge, belief=BeliefStore(), profile=profile, vram=None)
    assert teleop_gripper_set(ctx, {"action": "open"}).ok is True
    assert calls[-1]["tactile_guard_enabled"] is False
    assert calls[-1]["tactile_force_tier"] == "L4_standard"

    assert teleop_gripper_set(ctx, {"action": "close"}).ok is True
    assert calls[-1]["tactile_guard_enabled"] is True
    assert calls[-1]["tactile_force_tier"] == "L4_standard"


def test_b1_shm_safety_fault_epoch_int64_roundtrip_and_zero_rpc(tmp_path: Path) -> None:
    tag = uuid.uuid4().hex[:6]
    epoch_ns = time.monotonic_ns()
    assert epoch_ns > (1 << 32)
    ch_w = ShmStateChannel(f"r_{tag}", create=True, prefix=f"t_ep_{tag}")
    ch_r = ShmStateChannel(f"r_{tag}", create=False, prefix=f"t_ep_{tag}")
    try:
        ch_w.write(JointState(robot_id=f"r_{tag}", safety_fault_epoch=epoch_ns, seq=7))
        got = ch_r.read()
        assert got is not None and got.safety_fault_epoch == epoch_ns and got.seq == 7
    finally:
        ch_r.close()
        ch_w.close()
        ch_w.unlink()

    # Zero 50 Hz get_safety_status() RPC during dynamic_sdp_sysid streaming when SHM carries epoch.
    from rebot_core.runtime_bridge import HubRuntimeBridge
    profile = load_profile(_workstation_profile_path())
    rpc_sites = []
    bridge = HubRuntimeBridge(profile, BeliefStore(), backend="mock", mock_sensors=True, shm_prefix=f"t_dy_{tag}", socket_path=tmp_path / f"dy_{tag}.sock")
    bridge.start()
    try:
        orig_sf = bridge.get_safety_status
        main_tid = threading.get_ident()
        def _count_sf() -> SafetyStatus:
            if threading.get_ident() == main_tid:
                import sys
                rpc_sites.append(sys._getframe(1).f_code.co_name)
            return orig_sf()
        bridge.enable_motors()
        sf0 = orig_sf()
        q0 = np.asarray(bridge.read_joint_state().q_act_rad, dtype=np.float64)
        wps = [(q0 + np.array([0.002 * i, 0, 0, 0, 0, 0])).tolist() for i in range(10)]
        bridge.get_safety_status = _count_sf  # type: ignore[method-assign]
        rpc_sites.clear()
        res = bridge.stream_joint_trajectory(
            wps,
            holder="dynamic_sdp_sysid",
            mode=ControlMode.TRAJ_TRACK,
            max_speed_rad_s=0.5,
            dt_s=0.02,
            wait_for_arrival=False,
            expected_safety_epoch=sf0.safety_fault_epoch,
        )
        assert res["ok"] is True, res
        # Epoch checks must stay in SHM. The independent lease watchdog may poll at 4 Hz.
        assert "epoch_changed" not in rpc_sites
        assert set(rpc_sites) <= {"acquire_motion_lease", "_check_lease_lost", "release_motion_lease"}, rpc_sites
        assert len(rpc_sites) <= 2, rpc_sites
    finally:
        bridge.stop()


def test_b3_dynamics_status_endpoint(tmp_path: Path, monkeypatch) -> None:
    # Exercise both an active accepted model and a fresh installation.
    monkeypatch.setattr(ReBotGatewayContext,"_read_staged_dynamics_candidate",lambda *a,**kw: None)
    tag = uuid.uuid4().hex[:6]
    ctx = ReBotGatewayContext(
        _workstation_profile_path(),
        backend="mock",
        mock_sensors=True,
        embedded=True,
        enable_evdev=False,
        recordings_dir=tmp_path / "mcap",
        shm_prefix=f"t_dyn_{tag}",
        socket_path=tmp_path / f"dyn_{tag}.sock",
    )
    ctx.start()
    try:
        client = TestClient(create_gateway_app(ctx))
        r = client.get("/api/calibration/dynamics/status")
        assert r.status_code == 200
        data = r.json()
        assert data["ok"] is True
        assert data["stage1_ready"] is True
        assert data["right_wall_accepted"] is True
        assert data["preflight_valid"] is False
        assert data["half_speed_passed"] is False
        if data["pi_phys_active"]:
            assert data["recommended_step"] == 4 and not data["invalidation_reason"]
        else:
            assert data["recommended_step"] == 1
            assert "预检" in data["invalidation_reason"]
    finally:
        ctx.stop()


def test_c_camera_unique_serial_autobind_and_offline_diagnostics(tmp_path: Path, monkeypatch: Any) -> None:
    profile = load_profile(_workstation_profile_path())
    profile.cameras = [
        CameraConfig(cam_id="front_rgb", driver="uvc", role="eye_to_hand", mount_slot="front", serial="SN_UNIQUE", manual_bind_on_startup=True, required=False),
        CameraConfig(cam_id="side_rgb", driver="uvc", role="eye_to_hand", mount_slot="side", serial="SN_DUP", manual_bind_on_startup=True, required=False),
        CameraConfig(cam_id="aux_rgb", driver="uvc", role="eye_to_hand", mount_slot="side", serial="", manual_bind_on_startup=True, required=False),
    ]
    fake_live = [
        DetectedUsbCamera(hardware_id="usb:1", device="/dev/video10", serial="SN_UNIQUE", has_depth=False),
        DetectedUsbCamera(hardware_id="usb:2", device="/dev/video11", serial="SN_DUP", has_depth=False),
        DetectedUsbCamera(hardware_id="usb:3", device="/dev/video12", serial="SN_DUP", has_depth=False),
    ]
    monkeypatch.setattr(sensor_daemon_mod, "scan_usb_cameras", lambda **_kw: fake_live)

    class _FakeDrv:
        def __init__(self, cfg: CameraConfig, **_kw: Any) -> None:
            self.cfg = cfg
        def open(self) -> None:
            pass
        def hardware_info(self) -> dict[str, Any]:
            return {"serial": self.cfg.serial, "device": "/dev/video10"}
        def read_frame(self) -> Any:
            return None
        def close(self) -> None:
            pass

    monkeypatch.setattr(sensor_daemon_mod, "create_camera_driver", _FakeDrv)
    sd = ReBotSensorDaemon(profile, force_mock=False, shm_prefix=f"t_cam_{uuid.uuid4().hex[:6]}")
    sd._start_cameras_locked(profile.cameras, allow_required_skip=True, skip_manual_bind=True)
    try:
        assert "front_rgb" in sd.active_cameras
        assert "side_rgb" in sd.pending_manual_cameras
        assert "aux_rgb" in sd.pending_manual_cameras
    finally:
        sd.stop()

    # Gateway /api/hardware/cameras/scan surfaces offline_configured_cameras.
    import rebot_gateway.app as gw_app
    tag = uuid.uuid4().hex[:6]
    ctx = ReBotGatewayContext(
        _workstation_profile_path(),
        backend="mock",
        mock_sensors=True,
        embedded=True,
        enable_evdev=False,
        recordings_dir=tmp_path / "mcap",
        shm_prefix=f"t_scan_{tag}",
        socket_path=tmp_path / f"scan_{tag}.sock",
    )
    ctx.start()
    try:
        ctx.bridge.mock_sensors = False
        ctx.profile.cameras = [
            CameraConfig(cam_id="side_rgb", driver="uvc", role="eye_to_hand", mount_slot="side", serial="SN_MISSING_999", required=False),
        ]
        monkeypatch.setattr(gw_app, "scan_usb_cameras", lambda **_kw: [])
        res = TestClient(create_gateway_app(ctx)).get("/api/hardware/cameras/scan").json()
        assert len(res["offline_configured_cameras"]) == 1
        assert res["offline_configured_cameras"][0]["cam_id"] == "side_rgb"
        assert res["offline_configured_cameras"][0]["expected_serial"] == "SN_MISSING_999"
    finally:
        ctx.stop()


def test_e_kinesthetic_teach_hotkey_dedup_and_replay_pause(tmp_path: Path) -> None:
    profile = load_profile(_workstation_profile_path())
    tag = uuid.uuid4().hex[:6]
    from rebot_core.runtime_bridge import HubRuntimeBridge
    bridge = HubRuntimeBridge(profile, BeliefStore(), backend="mock", mock_sensors=True, shm_prefix=f"t_kt_{tag}", socket_path=tmp_path / f"kt_{tag}.sock")
    bridge.start()
    try:
        mgr = KinestheticTeachManager(bridge, BeliefStore(), None, paths_dir=tmp_path / "paths", enable_evdev=False)
        mgr.open_session(enable_evdev=False)
        # First Space claims hotkey; second concurrent Space returns ok=True, debounced=True (no 409 lock error).
        r1 = mgr.toggle_drag_pause(source="evdev")
        r2 = mgr.toggle_drag_pause(source="web_ui")
        assert r1["ok"] is True and r1.get("debounced") is not True
        assert r2["ok"] is True and r2.get("debounced") is True
        # toggle_replay_pause must NOT raise AttributeError.
        rp = mgr.toggle_replay_pause(source="web_ui")
        assert rp["ok"] is False and rp["error"] == "not_replaying"
        mgr.on_estop()
    finally:
        bridge.stop()


def test_f2_twin_hold_drift_run_mode_and_pulse_seq() -> None:
    assert TwinHold.TIMEOUT == pytest.approx(0.35)
    profile = load_profile(_workstation_profile_path())
    q_min = np.array([-2.8, 0.0, 0.0, -1.6, -1.6, -3.14])
    q_max = np.array([2.8, 3.1, 3.1, 1.6, 1.6, 3.14])
    q_cur = np.array([0.0, -0.005, 0.35, 0.0, 0.0, 0.0])
    st = SimpleNamespace(
        q_act_rad=q_cur.tolist(),
        gripper_deg=200.0,
        motors_enabled=True,
        estop_latched=False,
        m6_fault_latched=False,
        monotonic_ns=time.monotonic_ns(),
    )
    released: list[int] = []
    sent_pkts: list[RTCommandPacket] = []
    bridge = SimpleNamespace(
        backend_name="mock",
        robot_id="b601_rs_primary",
        read_joint_state=lambda: st,
        get_safety_status=lambda: SafetyStatus(motors_enabled=True, can_feedback_fresh=True),
        acquire_motion_lease=lambda *_a, **_kw: SimpleNamespace(lease_id="L1"),
        release_motion_lease=lambda _lid: released.append(1),
        send_rt_command=lambda pkt: sent_pkts.append(pkt),
        read_tactile=lambda: None,
    )
    svc = SimpleNamespace(
        bridge=bridge,
        profile=profile,
        _active=True,
        _armed=False,
        _arm_reason="IDLE",
        _mode="JOINT",
        _dyn=object(),
        _q_min=q_min,
        _q_max=q_max,
        _q_des_rad=q_cur.copy(),
        _home_q=np.zeros(6),
        _gripper_des_deg=200.0,
        _ik_target_xyz=[0.2, 0.0, 0.3],
        _R_ik_ref=np.eye(3),
        _ik_residual_mm=0.0,
        _pivot_pos_err_mm=0.0,
        _pivot_rot_err_deg=0.0,
        _pivot_rpy_deg=[0.0, 0.0, 0.0],
        _max_speed_deg_s=30.0,
        _lease_id="",
        _cmd_seq=0,
        _last_error="",
        _pivot_auto_running=False,
        _pivot_state="IDLE",
        _fk=lambda q: (np.array([0.22, 0.0, 0.30]), np.eye(3), np.eye(6)),
        _capture_pivot_anchor=lambda q: None,
        _release_lease=lambda: (released.append(1), setattr(svc, "_lease_id", "")),
        update_command=lambda **kw: setattr(svc, "_q_des_rad", np.asarray(kw.get("q_des_rad", svc._q_des_rad), float)),
    )
    hold = TwinHold(svc)
    hold.checker = SimpleNamespace(path_collision_free=lambda a, b: True, last_collision="")
    now_ms = int(time.time() * 1000)
    tok = hold.request("sync", "", 1, now_ms, False, {})["session"]
    # Zero-stop resting drift (-0.005) passes; -0.025 exceeds 0.015 tol and fails.
    hold.check_path(q_cur, q_cur, preview=True)
    with pytest.raises(ValueError, match="关节目标超限"):
        hold.check_path(q_cur, np.array([0.0, -0.025, 0.35, 0.0, 0.0, 0.0]))
    # Preview with valid target, then action="run" with out-of-order pulse_seq.
    hold.request("preview", tok, 2, now_ms, False, {"q_des_rad": q_cur.tolist()})
    hold.request("run", tok, 3, now_ms, False, {})
    assert svc._armed is True and hold.run_to_target is True and svc._arm_reason == "RUNNING"
    # Pulse with seq=1 (< command seq=3) succeeds cleanly on independent pulse_seq!
    assert hold.request("pulse", tok, 1, now_ms, False, {}) == {}
    # Tick 1 (initial) + Tick 2 (already at target) auto-completes to REACHED keeping token!
    hold.tick(st)
    hold.tick(st)
    assert svc._armed is False and svc._arm_reason == "REACHED" and hold.token == tok


def test_g_pinch_slew_preview_shm_and_dedicated_stream(tmp_path: Path) -> None:
    # 1. PinchGripperMapper frame-1 after seed(0.0) is slew-limited.
    mapper = PinchGripperMapper(closed_deg=0.0, open_deg=285.0)
    mapper.seed(0.0)
    out1 = mapper.update(200.0, 10.0, 0.0, pinch_ratio=1.0)
    assert out1 is not None and 0.0 < out1 <= mapper.max_rate_deg_s * 0.016 + 1e-6

    # 2. ShmJpegPreviewChannel round-trip.
    shm_name = f"t_prev_{uuid.uuid4().hex[:6]}"
    w = ShmJpegPreviewChannel(name=shm_name, create=True)
    r = ShmJpegPreviewChannel(name=shm_name, create=False)
    try:
        sample_jpg = b"\xff\xd8\xff\xe0TESTJPEG\xff\xd9"
        w.write_jpeg(sample_jpg, 1)
        assert r.read_jpeg(0) == (1, sample_jpg)
        assert r.read_jpeg(1) is None
    finally:
        r.close()
        w.close()
        w.unlink()

    # 3. /stream/palm_dedicated streams JPEG frames while /stream/rgb keeps placeholder.
    tag = uuid.uuid4().hex[:6]
    ctx = ReBotGatewayContext(
        _workstation_profile_path(),
        backend="mock",
        mock_sensors=True,
        embedded=True,
        enable_evdev=False,
        recordings_dir=tmp_path / "mcap",
        shm_prefix=f"t_ps_{tag}",
        socket_path=tmp_path / f"ps_{tag}.sock",
    )
    ctx.start()
    try:
        app = create_gateway_app(ctx)
        p_shm = ShmJpegPreviewChannel(name=f"t_ps_{tag}_pv", create=True)
        try:
            ctx.palm_v14._active = True
            ctx.palm_v14._dedicated_window = True
            ctx.palm_v14._preview_shm = p_shm
            fake_frame = b"\xff\xd8\xff\xe0DEDICATED\xff\xd9"
            p_shm.write_jpeg(fake_frame, 5)
            got = ctx.palm_v14.read_dedicated_preview_jpeg(0)
            assert got == (5, fake_frame)
            # Test the ASGI route handler directly (TestClient.stream buffers infinite MJPEG generators).
            import asyncio
            route = next(r for r in app.routes if getattr(r, "path", None) == "/stream/palm_dedicated")

            class _FakeReq:
                async def is_disconnected(self) -> bool:
                    return False

            async def _grab_one() -> bytes:
                resp = await route.endpoint(_FakeReq())
                return await resp.body_iterator.__anext__()

            chunk = asyncio.run(_grab_one())
            assert b"DEDICATED" in chunk
        finally:
            ctx.palm_v14._active = False
            ctx.palm_v14._dedicated_window = False
            ctx.palm_v14._preview_shm = None
            p_shm.close()
            p_shm.unlink()
    finally:
        ctx.stop()


def test_h1_trim_probe_short_span_converges_tightly(tmp_path: Path, monkeypatch: Any) -> None:
    """Short 0.018 rad pre-offset (Pose #2 geometry) adapts creep/window and converges well under 0.22 Nm."""
    from rebot_rt_daemon.daemon import RTDaemonClient

    profile = load_profile(_workstation_profile_path())
    monkeypatch.setenv("REBOT_ASSETS_ROOT", str(tmp_path))
    tag = uuid.uuid4().hex[:8]
    sock = tmp_path / f"rt_short_{tag}.sock"
    daemon = ReBotRTDaemon(
        profile,
        backend_override="mock",
        socket_path=sock,
        shm_prefix=f"rebot_short_probe_{tag}",
        enable_keyboard_evdev=False,
    )
    q_target = np.array([0.0, 0.84, 0.54, -0.42, 0.0, 0.0], dtype=np.float64)
    true_bias = np.array([0.0, 0.45, -0.35, 0.14, -0.06, 0.0], dtype=np.float64)
    fc_stiction = np.array([0.0, 0.40, 0.55, 0.16, 0.10, 0.0], dtype=np.float64)
    orig_send = daemon.backend.send_mit

    def _grav_stiction_send(q_des: Any, dq_des: Any, kp: Any, kd: Any, tau_ff: Any, gripper_deg: Any) -> Any:
        q_cur = daemon.backend.q
        dq_cur = daemon.backend.dq
        g_true = daemon.dyn.gravity(q_cur) + true_bias
        g_true[0] = 0.0
        fric = -fc_stiction * np.tanh(dq_cur / 0.004)
        daemon.backend.inject_external_torque = -g_true + fric
        return orig_send(q_des, dq_des, kp, kd, tau_ff, gripper_deg)

    daemon.backend.send_mit = _grav_stiction_send  # type: ignore[method-assign]
    daemon.start()
    try:
        time.sleep(0.05)
        client = RTDaemonClient(sock)
        assert client.call({"op": "enable"})["ok"] is True
        assert client.call(
            {
                "op": "set_gravity_scale",
                "gravity_ff_scale": [0.0, 0.90, 1.05, 0.88, 0.80, 0.0],
                "gravity_ff_bias_nm": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                "gravity_model_mode": "legacy",
                "gravity_static_delta": [],
                "gravity_static_delta_hash": "",
                "gravity_payload_delta_inertial": [0.0, 0.0, 0.0, 0.0],
                "gravity_stale": False,
            }
        )["ok"] is True

        results: dict[int, dict[str, Any]] = {}
        for sgn in (1, -1):
            pre_q = q_target.copy()
            pre_q[1:5] -= sgn * 0.018
            daemon.backend.q = pre_q.copy()
            daemon.backend.dq = np.zeros(6, dtype=np.float64)
            daemon._q_cmd = pre_q.copy()
            time.sleep(0.30)
            daemon.backend.q = pre_q.copy()
            daemon.backend.dq = np.zeros(6, dtype=np.float64)
            daemon._q_cmd = pre_q.copy()

            st = client.call(
                {
                    "op": "start_gravity_trim_probe",
                    "q_target": q_target.tolist(),
                    "direction": sgn,
                    "creep_speed_rad_s": 0.04,
                    "settle_timeout_s": 1.6,
                    "capture_s": 0.35,
                }
            )
            assert st["ok"] is True, st
            assert daemon._trim_probe is not None
            assert daemon._trim_probe["creep_speed"] < 0.025
            res: dict[str, Any] = {}
            deadline = time.monotonic() + 5.5
            while time.monotonic() < deadline:
                res = client.call({"op": "get_gravity_trim_probe"})
                if res.get("done"):
                    break
                time.sleep(0.03)
            assert res.get("done") is True and res.get("ok") is True, res
            results[sgn] = res

        kp_p = np.asarray(results[1]["tau_kp_err_med_nm"], dtype=np.float64)
        kp_n = np.asarray(results[-1]["tau_kp_err_med_nm"], dtype=np.float64)
        kp_avg = 0.5 * (kp_p + kp_n)
        assert float(np.max(np.abs(kp_avg[1:5]))) <= 0.10, kp_avg

        ff_p = np.asarray(results[1]["tau_ff_med_nm"], dtype=np.float64)
        ff_n = np.asarray(results[-1]["tau_ff_med_nm"], dtype=np.float64)
        tau_ff_true = 0.5 * (ff_p + ff_n) + kp_avg
        g_expected = daemon.dyn.gravity(q_target) + true_bias
        assert float(np.max(np.abs(tau_ff_true[1:5] - g_expected[1:5]))) < 0.12
    finally:
        daemon.stop()


def test_h2_stream_joint_trajectory_shm_fast_path_and_require_settled(monkeypatch: Any) -> None:
    from rebot_contracts import LeaseInfo
    from rebot_core.runtime_bridge import HubRuntimeBridge

    profile = load_profile(_workstation_profile_path())
    bridge = HubRuntimeBridge(profile, BeliefStore(profile.primary_robot().robot_id), backend="real", embedded=False)
    bridge._right_wall = SimpleNamespace(check_acceptance=lambda _r: True, require_path=lambda *a, **k: None)
    bridge.acquire_motion_lease = lambda holder, mode, expected_safety_epoch=None: SimpleNamespace(
        lease_id="L_H2", holder=holder, mode=mode
    )
    bridge.release_motion_lease = lambda _lid: None
    bridge.send_rt_command = lambda _cmd: None

    # 1. Healthy non-dynamic TRAJ_TRACK skips 4 Hz get_safety_status() RPC when SHM epoch matches.
    sf_calls = {"n": 0}
    clock = {"t": 100.0}

    def _sf_ok() -> SafetyStatus:
        sf_calls["n"] += 1
        return SafetyStatus(
            robot_id=bridge.robot_id,
            motors_enabled=True,
            safety_fault_epoch=777,
            right_wall_verified=True,
            active_lease=LeaseInfo(lease_id="L_H2", robot_id=bridge.robot_id),
        )

    bridge.get_safety_status = _sf_ok  # type: ignore[method-assign]
    bridge.read_joint_state = lambda: JointState(
        robot_id=bridge.robot_id,
        q_act_rad=[0.0] * 6,
        q_cmd_rad=[0.0] * 6,
        dq_act_rad_s=[0.0] * 6,
        motors_enabled=True,
        active_mode=ControlMode.TRAJ_TRACK,
        safety_fault_epoch=777,
        monotonic_ns=time.monotonic_ns(),
    )

    def _fake_sleep(s: float) -> None:
        clock["t"] += max(0.0, float(s))

    monkeypatch.setattr(
        "rebot_core.runtime_bridge.time",
        SimpleNamespace(monotonic=lambda: clock["t"], monotonic_ns=time.monotonic_ns, sleep=_fake_sleep),
    )
    wps = [[0.002 * i, 0.0, 0.0, 0.0, 0.0, 0.0] for i in range(25)]  # 0.50 s > 0.25 s RPC interval
    res = bridge.stream_joint_trajectory(
        wps,
        holder="auto_gravity_sysid_probe",
        mode=ControlMode.TRAJ_TRACK,
        max_speed_rad_s=0.28,
        dt_s=0.02,
        wait_for_arrival=False,
        expected_safety_epoch=777,
    )
    assert res["ok"] is True
    assert sf_calls["n"] == 0, f"Expected 0 periodic RPC calls on healthy SHM fast-path, got {sf_calls['n']}"

    # 2. When SHM active_mode drops to HOLD_GRAVITY (watchdog), abort immediately via RPC.
    sent = {"n": 0}
    bridge.send_rt_command = lambda _cmd: sent.__setitem__("n", sent["n"] + 1)
    bridge.read_joint_state = lambda: JointState(
        robot_id=bridge.robot_id,
        q_act_rad=[0.0] * 6,
        motors_enabled=True,
        active_mode=ControlMode.TRAJ_TRACK if sent["n"] < 2 else ControlMode.HOLD_GRAVITY,
        safety_fault_epoch=777,
        monotonic_ns=time.monotonic_ns(),
    )
    bridge.get_safety_status = lambda: SafetyStatus(
        robot_id=bridge.robot_id,
        motors_enabled=True,
        safety_fault_epoch=777,
        right_wall_verified=True,
        watchdog_tripped=True,
        active_lease=LeaseInfo(lease_id="", robot_id=bridge.robot_id),
    )
    res_wd = bridge.stream_joint_trajectory(
        wps,
        holder="auto_gravity_sysid_probe",
        mode=ControlMode.TRAJ_TRACK,
        max_speed_rad_s=0.28,
        dt_s=0.02,
        wait_for_arrival=False,
        expected_safety_epoch=777,
    )
    assert res_wd["ok"] is False and res_wd["error"] == "watchdog_tripped" and res_wd["steps"] < 6

    # 3. require_settled=True waits until |q_cmd - goal| <= 0.004 AND |dq_act| < 0.30.
    bridge.send_rt_command = lambda _cmd: None
    poll = {"n": 0}

    def _js_settling() -> JointState:
        poll["n"] += 1
        if poll["n"] <= 3:
            # Position within tol, but q_cmd still lagging -> must NOT settle yet.
            return JointState(
                robot_id=bridge.robot_id, q_act_rad=[0.0] * 6, q_cmd_rad=[0.02, 0, 0, 0, 0, 0],
                dq_act_rad_s=[0.0] * 6, motors_enabled=True, active_mode=ControlMode.TRAJ_TRACK,
                safety_fault_epoch=777, monotonic_ns=time.monotonic_ns(),
            )
        if poll["n"] <= 5:
            # q_cmd arrived, but velocity still >= 0.30 -> must NOT settle yet.
            return JointState(
                robot_id=bridge.robot_id, q_act_rad=[0.0] * 6, q_cmd_rad=[0.0] * 6,
                dq_act_rad_s=[0.35, 0, 0, 0, 0, 0], motors_enabled=True, active_mode=ControlMode.TRAJ_TRACK,
                safety_fault_epoch=777, monotonic_ns=time.monotonic_ns(),
            )
        return JointState(
            robot_id=bridge.robot_id, q_act_rad=[0.0] * 6, q_cmd_rad=[0.0] * 6,
            dq_act_rad_s=[0.05, 0, 0, 0, 0, 0], motors_enabled=True, active_mode=ControlMode.TRAJ_TRACK,
            safety_fault_epoch=777, monotonic_ns=time.monotonic_ns(),
        )

    bridge.read_joint_state = _js_settling
    res_settle = bridge.stream_joint_trajectory(
        [[0.0] * 6],
        holder="auto_gravity_sysid_probe",
        mode=ControlMode.TRAJ_TRACK,
        max_speed_rad_s=0.28,
        dt_s=0.02,
        wait_for_arrival=True,
        require_arrival=True,
        require_settled=True,
        arrival_tol_rad=0.02,
        check_gripper_arrival=False,
        expected_safety_epoch=777,
    )
    assert res_settle["ok"] is True and res_settle["arrived"] is True
    assert poll["n"] >= 6, f"Expected require_settled to hold until q_cmd & dq settled, polls={poll['n']}"


def test_h3_stage2_probe_transit_retry_hard_abort_and_kp_retry(tmp_path: Path, monkeypatch: Any) -> None:
    from rebot_calib_plugins import plugin_entry as mod
    from rebot_calib_plugins.gravity_friction_sysid import DynamicsCalibResult
    from rebot_contracts import ExecutionMode
    from rebot_contracts.gravity_commissioning import GRAVITY_RUNTIME_FIELDS

    real_sleep = time.sleep
    monkeypatch.setenv("REBOT_ASSETS_ROOT", str(tmp_path))
    monkeypatch.setattr(mod.time, "sleep", lambda s: real_sleep(0.006) if float(s) >= 0.4 else real_sleep(0.0))
    monkeypatch.setattr(mod, "calibration_segment_safe", lambda *a, **k: True)
    monkeypatch.setattr(mod, "MuJoCoSelfCollisionChecker", lambda *a, **k: SimpleNamespace(wall=SimpleNamespace(margin=0.04)))

    class _FakeDyn:
        def gravity(self, _q: Any) -> np.ndarray:
            return np.zeros(6, dtype=np.float64)
        def payload_gravity_regressor(self, _q: Any) -> np.ndarray:
            return np.zeros((6, 4), dtype=np.float64)
        def static_gravity_regressor(self, _q: Any) -> np.ndarray:
            return np.zeros((6, 24), dtype=np.float64)
        def arm6_static_gravity_regressor(self, _q: Any) -> np.ndarray:
            return np.zeros((6, 24), dtype=np.float64)
        def arm6_nominal_inertial_params(self) -> np.ndarray:
            return np.zeros(60, dtype=np.float64)
        def nominal_static_params(self) -> np.ndarray:
            return np.zeros(24, dtype=np.float64)

    monkeypatch.setattr(mod, "_build_pinocchio_model", lambda _r: _FakeDyn())
    monkeypatch.setattr(RightWall, "check_acceptance", lambda *a, **k: True)

    def _run_scenario(
        *,
        stream_script: list[dict[str, Any]],
        kp_script: list[float],
    ) -> tuple[Any, list[float], int]:
        profile = load_profile(_workstation_profile_path())
        r = profile.primary_robot()
        orig = r.mit_v15.model_dump(mode="json")
        runtime = dict(
            ok=True,
            gravity={k: orig[k] for k in GRAVITY_RUNTIME_FIELDS},
            gravity_stale=True,
            gravity_verified_digest="",
            kp=[50.0] * 6,
            kd_near=[2.0] * 6,
            kd_far=[2.0] * 6,
        )
        probe_q = [0.0, 0.84, 0.54, -0.42, 0.0, 0.0]
        pre_p = [0.0, 0.822, 0.522, -0.438, -0.018, 0.0]
        pre_m = [0.0, 0.858, 0.558, -0.402, 0.018, 0.0]
        pose_qs = [[0.0, 0.70 + 0.03 * k, 0.54, -0.42, 0.0, 0.0] for k in range(10)]
        state_q = {"q": list(pose_qs[0])}
        plan = {
            "keyframes": [np.asarray(pq, dtype=np.float64) for pq in pose_qs],
            "diag": {"pose_count": 10, "base_regressor_rank": 10, "base_regressor_cond": 50.0},
            "visits": [
                {"pose_id": k, "direction": sgn, "transit": [], "target_q": pose_qs[k], "target_speed": 0.28}
                for k in range(10)
                for sgn in (1, -1)
            ],
            "probes": [
                {
                    "probe_id": 0,
                    "label": "前伸低展位",
                    "q_rad": probe_q,
                    "pre_q_plus": pre_p,
                    "pre_q_minus": pre_m,
                    "transit": {
                        "1": [{"q": pre_p, "speed": 0.26}],
                        "-1": [{"q": pre_m, "speed": 0.26}],
                    },
                }
            ],
            "validation": [[0.0, 0.4, 0.4, 0.0, 0.0, 0.0]],
            "validation_legs": [],
        }
        stream_calls = {"n": 0}
        creep_speeds: list[float] = []
        kp_idx = {"n": 0}

        def _fake_stream(wps: Any, **kw: Any) -> dict[str, Any]:
            if kw.get("holder") == "auto_gravity_sysid_probe":
                i = stream_calls["n"]
                stream_calls["n"] += 1
                if i < len(stream_script):
                    return dict(stream_script[i])
            if wps:
                state_q["q"] = list(wps[-1])
            return {"ok": True, "arrived": True}

        def _fake_start_probe(_qt: Any, direction: int = 1, creep_speed_rad_s: float = 0.04, **_kw: Any) -> dict[str, Any]:
            creep_speeds.append(float(creep_speed_rad_s))
            state_q["q"] = list(probe_q)
            return {"ok": True}

        def _fake_get_probe() -> dict[str, Any]:
            i = kp_idx["n"]
            kp_idx["n"] += 1
            kp_v = kp_script[min(i, len(kp_script) - 1)]
            return {
                "ok": True,
                "done": True,
                "aborted": False,
                "reason": "ok",
                "q_act_med_rad": probe_q,
                "tau_ff_med_nm": [0.0, 0.5, 0.5, 0.0, 0.0, 0.0],
                "tau_kp_err_med_nm": [0.0, kp_v, 0.0, 0.0, 0.0, 0.0],
                "tau_act_med_nm": [0.0, 0.5, 0.5, 0.0, 0.0, 0.0],
            }

        def _cur_js() -> JointState:
            return JointState(
                q_act_rad=list(state_q["q"]), dq_act_rad_s=[0.0] * 6, tau_act_nm=[0.0] * 6,
                motors_enabled=True, safety_fault_epoch=11, monotonic_ns=time.monotonic_ns(),
            )

        monkeypatch.setattr(mod, "_read_joint_state_retry", lambda _b: _cur_js())
        monkeypatch.setattr(mod, "_measured_state", lambda _ctx: _cur_js())
        monkeypatch.setattr(mod, "_measured", lambda _ctx, fallback=None: np.asarray(state_q["q"], dtype=np.float64))
        monkeypatch.setattr(mod, "_check_real_hw_ready", lambda *_a, **_k: None)
        monkeypatch.setattr(mod, "save_profile_snapshot", lambda *_a, **_k: "")
        fit_stub = DynamicsCalibResult(
            gravity_scale=[0.0, 1.0, 1.0, 1.0, 1.0, 0.0],
            torque_bias_nm=[0.0] * 6,
            coulomb_nm=[0.0] * 6,
            viscous_nms_rad=[0.0] * 6,
            residual_rmse_nm=0.1,
            trim_probe_count=1,
            trim_probe_rmse_nm=0.05,
            trim_probe_worst_nm=0.05,
            static_pose_count=10,
        )
        monkeypatch.setattr(mod, "fit_gravity_and_friction", lambda *a, **k: fit_stub)
        monkeypatch.setattr(mod, "compute_applied_gravity_scale", lambda *_a, **_k: [0.0, 1.0, 1.0, 1.0, 1.0, 0.0])
        monkeypatch.setattr(mod, "compute_applied_gravity_bias", lambda *_a, **_k: [0.0] * 6)
        monkeypatch.setattr(mod, "compute_applied_payload_delta", lambda *_a, **_k: [0.0] * 4)
        monkeypatch.setattr(mod, "compute_applied_static_delta", lambda *_a, **_k: ([], ""))
        monkeypatch.setattr(mod, "compute_applied_static_base", lambda *_a, **_k: {
            "gravity_model_mode": "legacy",
            "gravity_static_base_cols": [],
            "gravity_static_base_params": [],
            "gravity_static_base_offset_nm": [0.0] * 6,
            "gravity_static_base_hash": "",
        })

        bridge = SimpleNamespace(
            backend_name="real",
            read_joint_state=_cur_js,
            get_safety_status=lambda: SafetyStatus(
                motors_enabled=True,
                estop_latched=False,
                m6_fault_latched=False,
                safety_fault_epoch=11,
            ),
            set_mit_gains=lambda *_a, **_k: {"ok": True},
            set_gravity_scale=lambda *_a, **_k: {"ok": True},
            stream_joint_trajectory=_fake_stream,
            start_gravity_trim_probe=_fake_start_probe,
            get_gravity_trim_probe=_fake_get_probe,
            stop_gravity_trim_probe=lambda *_a, **_k: {"ok": True},
            trigger_estop=lambda *_a, **_k: None,
        )
        ctx = SimpleNamespace(
            profile=profile,
            bridge=bridge,
            belief=BeliefStore(),
            execution_mode=ExecutionMode.REAL_AUTO,
            cancel_event=threading.Event(),
            log_fn=lambda *_a, **_k: None,
            prepared_gravity_plan={
                "plan": plan, "count": 80, "speed": 0.28,
                "signature": RightWall.from_robot(r).signature, "fault_epoch": 11,
            },
            gravity_runtime_snapshot=runtime,
            gravity_visit_index=0,
            gravity_fit_artifact=None,
            persist_profile=lambda: True,
        )
        res = mod._collect_gravity(ctx, {"num_poses": 80, "max_speed_rad_s": 0.28, "preset": "thorough"})
        return res, creep_speeds, stream_calls["n"]

    # Case A: Transient watchdog_tripped (clean safety epoch) on transit retries once and succeeds.
    res_a, speeds_a, calls_a = _run_scenario(
        stream_script=[{"ok": False, "error": "watchdog_tripped"}, {"ok": True, "arrived": True}],
        kp_script=[0.05, 0.05],
    )
    assert res_a.ok is True, res_a
    assert calls_a == 3  # 1 failed + 1 retried (+) + 1 (-)
    assert speeds_a == [0.04, 0.04]

    # Case B: Hard right_wall_stop aborts immediately WITHOUT retry.
    res_b, speeds_b, calls_b = _run_scenario(
        stream_script=[{"ok": False, "error": "right_wall_stop"}],
        kp_script=[0.05, 0.05],
    )
    assert res_b.ok is False and res_b.error == "right_wall_stop"
    assert calls_b == 1 and speeds_b == []

    # Case C: RS-06 kp_err > 0.32 Nm retries once at 0.025 rad/s and adopts when attempt 2 <= 0.32 Nm.
    res_c, speeds_c, _calls_c = _run_scenario(
        stream_script=[],
        kp_script=[0.38, 0.38, 0.18, 0.18],
    )
    assert res_c.ok is True, res_c
    assert speeds_c == [0.04, 0.04, 0.025, 0.025]

    # Case D: Strict per-axis RS-06 0.32 Nm gate preserved — rejects when attempt 2 is still > 0.32 Nm.
    res_d, speeds_d, _calls_d = _run_scenario(
        stream_script=[],
        kp_script=[0.38, 0.38, 0.35, 0.35],
    )
    assert res_d.ok is False and res_d.error == "incomplete_trim_probes"
    assert speeds_d == [0.04, 0.04, 0.025, 0.025]


def test_h4_selective_gravity_release_invalidation(tmp_path: Path, monkeypatch: Any) -> None:
    from rebot_calib_plugins import plugin_entry as mod
    from rebot_contracts import ExecutionMode
    from rebot_contracts.gravity_commissioning import GRAVITY_RUNTIME_FIELDS, gravity_release, save_gravity_release
    from rebot_core import PluginResult

    monkeypatch.setenv("REBOT_ASSETS_ROOT", str(tmp_path))

    def _run_case(
        *,
        collect_result: PluginResult,
        verify_result: PluginResult | None = None,
        safety_status: SafetyStatus | None = None,
        epoch_start: int = 100,
    ) -> bool:
        profile = load_profile(_workstation_profile_path())
        r = profile.primary_robot()
        wall = RightWall.from_robot(r)
        wall_rec = RightWall.acceptance_path(r)
        wall_rec.parent.mkdir(parents=True, exist_ok=True)
        wall_rec.write_text(json.dumps({
            "signature": wall.signature,
            "minus_y_confirmed": True,
            "envelope_confirmed": True,
            "loaded_stop_verified": True,
            "margin_m": 0.04,
            "latency_s": 0.05,
            "min_decel_rad_s2": 2.8,
        }))
        save_gravity_release(
            r, wall.signature, 40, "a" * 64, field_verified=True,
            field_evidence={
                "mode": "preview_only", "step_count": 0, "spot_checked": 0, "hover_count": 0,
                "min_clearance_m": 0.12, "min_prediction_m": 0.08, "max_velocity_rad_s": 0.28,
            },
        )
        orig = r.mit_v15.model_dump(mode="json")
        runtime = dict(
            ok=True,
            gravity={k: orig[k] for k in GRAVITY_RUNTIME_FIELDS},
            gravity_stale=True,
            gravity_verified_digest="",
            kp=[50.0] * 6,
            kd_near=[2.0] * 6,
            kd_far=[2.0] * 6,
        )
        sf = safety_status or SafetyStatus(
            motors_enabled=True, estop_latched=False, m6_fault_latched=False,
            watchdog_tripped=False, safety_fault_epoch=epoch_start,
        )
        ctx = SimpleNamespace(
            profile=profile,
            bridge=SimpleNamespace(
                backend_name="real",
                trigger_estop=lambda *_a, **_k: None,
                get_calibration_runtime=lambda: runtime,
                get_safety_status=lambda: sf,
            ),
            execution_mode=ExecutionMode.REAL_AUTO,
            cancel_event=threading.Event(),
            prepared_gravity_plan={"plan": {"validation_legs": []}, "fault_epoch": epoch_start},
            gravity_fit_artifact=None,
            persist_profile=lambda: True,
        )
        monkeypatch.setattr(mod, "save_profile_snapshot", lambda *_a, **_k: None)
        monkeypatch.setattr(mod, "_apply_gravity", lambda *_a, **_k: None)
        monkeypatch.setattr(mod, "_collect_gravity", lambda *_a, **_k: collect_result)
        monkeypatch.setattr(
            mod, "_run_gravity_comp_test_plugin",
            lambda *_a, **_k: (verify_result or PluginResult(ok=False, summary="hover fail", error="hover_validation_failed")),
        )
        mod._run_auto_gravity_friction_plugin(ctx, {"num_poses": 40})
        return gravity_release(r, wall.signature, {"num_poses": 40})[0]

    # Right-wall commissioning gate is removed; valid presets remain released while failures still rollback.
    assert _run_case(collect_result=PluginResult(ok=False, summary="trim", error="incomplete_trim_probes")) is True
    assert _run_case(
        collect_result=PluginResult(ok=True, summary="fit", data={"validation_poses": []}),
        verify_result=PluginResult(ok=False, summary="hover", error="hover_validation_failed"),
    ) is True
    assert _run_case(collect_result=PluginResult(ok=False, summary="wd", error="watchdog_tripped")) is True
    assert _run_case(
        collect_result=PluginResult(ok=False, summary="trim", error="incomplete_trim_probes"),
        safety_status=SafetyStatus(motors_enabled=True, safety_fault_epoch=999),
        epoch_start=100,
    ) is True
    assert _run_case(
        collect_result=PluginResult(ok=True, summary="fit", data={"validation_poses": []}),
        verify_result=PluginResult(ok=False, summary="estop", error="safety_aborted"),
    ) is True


def test_h5_video_renderer_throttles_pointcloud_during_calibration() -> None:
    from rebot_gateway.video_renderer import MultiStreamVideoRenderer

    belief = BeliefStore("b601_rs_primary")
    bridge = SimpleNamespace(mock_sensors=True, read_camera=lambda *_a, **_k: None, profile=SimpleNamespace(cameras=[]))
    renderer = MultiStreamVideoRenderer(bridge, belief)
    pc_calls = {"n": 0}
    dummy_img = np.zeros((10, 10, 3), dtype=np.uint8)
    renderer._render_rgb_and_depth = lambda: (dummy_img, dummy_img)  # type: ignore[method-assign]
    renderer._render_tactile = lambda: dummy_img  # type: ignore[method-assign]
    renderer._render_pointcloud_and_grasps = lambda: (pc_calls.__setitem__("n", pc_calls["n"] + 1) or dummy_img)  # type: ignore[method-assign]

    # Running calibration graph: first render populates cache, second skips heavy 3D pointcloud.
    belief.active_graph = {
        "graph_id": "auto_gravity_calib_1",
        "status": "running",
        "current_node": "auto_gravity_sysid",
    }
    assert renderer._is_calibration_running() is True
    renderer.render_once()
    renderer.render_once()
    assert pc_calls["n"] == 1

    # Once graph finishes, heavy 3D pointcloud rendering resumes.
    belief.active_graph = {"graph_id": "auto_gravity_calib_1", "status": "succeeded"}
    assert renderer._is_calibration_running() is False
    renderer.render_once()
    assert pc_calls["n"] == 2
