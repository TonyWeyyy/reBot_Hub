"""Offline regression tests for TCP_PIVOT heartbeat/V13 gripper guard and Visual Grasp end-to-end fixes."""

from __future__ import annotations

import math
import time
import uuid
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from rebot_contracts import (
    CameraFrameMeta,
    ControlMode,
    DetectedObject,
    ExecutionMode,
    RTCommandPacket,
    SafetyStatus,
    ShmCommandChannel,
    ShmTactileChannel,
    TactileFrame,
    get_hub_root,
    load_profile,
    v13,
)
from rebot_core import BeliefStore, HubRuntimeBridge, PluginExecutionContext, PluginRegistry, VramSlotManager
from rebot_gateway import ReBotGatewayContext
from rebot_grasp_plugins.deep_grasp_estimators import estimate_obb_grasps
from rebot_grasp_plugins.grasp_planner import plan_grasp_candidates
from rebot_grasp_plugins.tactile_pick_place import execute_tactile_pick
from rebot_rt_daemon import ReBotRTDaemon


def _workstation_profile_path() -> Path:
    return get_hub_root() / "configs" / "profiles" / "b601_rs_workstation.yaml"


def _mock_profile_path() -> Path:
    return get_hub_root() / "configs" / "profiles" / "b601_rs_gemini305_soft_tactile.yaml"


def test_tcp_pivot_survives_past_watchdog_and_stops_cleanly(tmp_path: Path) -> None:
    """HubRuntimeBridge heartbeat keeps L0 TCP_PIVOT alive >3.6s while preserving 3.0s crash watchdog."""
    prof = load_profile(_mock_profile_path())
    tag = uuid.uuid4().hex[:6]
    belief = BeliefStore(prof.primary_robot().robot_id)
    bridge = HubRuntimeBridge(
        prof,
        belief,
        backend="mock",
        mock_sensors=True,
        embedded=True,
        enable_evdev=False,
        shm_prefix=f"t_piv_hb_{tag}",
        socket_path=tmp_path / f"rt_piv_hb_{tag}.sock",
    )
    bridge.start()
    try:
        bridge.enable_motors()
        # Move away from zero cradle to HOME so pivot orbit is well-conditioned.
        hm = bridge.move_to_home_smooth(max_speed_rad_s=0.55)
        assert hm["ok"] is True

        res = bridge.set_tcp_pivot(
            True,
            config={"pattern": "figure8", "period_s": 5.0, "max_speed_deg_s": 25.0},
            holder="teleop_tcp_pivot",
        )
        assert res["active"] is True
        hb_thread = bridge._tcp_pivot_hb_thread
        assert hb_thread is not None and hb_thread.is_alive()

        # Run strictly past L0's 3.0s watchdog timeout.
        time.sleep(3.5)
        st_live = bridge.get_tcp_pivot_status()
        sf_live = bridge.get_safety_status()
        assert st_live["active"] is True, (st_live, sf_live)
        assert st_live["active_mode"] == int(ControlMode.TCP_PIVOT)
        assert sf_live.watchdog_tripped is False
        assert st_live["telemetry"]["cmd_pos_err_norm_mm"] < 2.0

        # Smooth stop with return_to_anchor keeps heartbeat alive until HOLD_GRAVITY settles.
        bridge.stop_tcp_pivot(return_to_anchor=True)
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline and bridge.get_tcp_pivot_status()["active"]:
            time.sleep(0.08)
        assert bridge.get_tcp_pivot_status()["active"] is False
        if hb_thread is not None:
            hb_thread.join(timeout=1.5)
            assert not hb_thread.is_alive()

        # Crash simulation: kill ONLY the heartbeat thread and verify L0 3.0s watchdog STILL trips!
        bridge.set_tcp_pivot(
            True,
            config={"pattern": "figure8", "period_s": 5.0},
            holder="teleop_tcp_pivot_crash_test",
        )
        assert bridge.get_tcp_pivot_status()["active"] is True
        bridge._stop_tcp_pivot_heartbeat()
        # Allow any final in-flight heartbeat to be consumed by L0, then advance lease
        # heartbeat timestamp deterministically to >3.0s stale (same as 3.2s real silence).
        assert bridge.rt_daemon is not None
        time.sleep(0.05)
        with bridge.rt_daemon._state_lock:
            bridge.rt_daemon._lease.last_heartbeat_ns = time.monotonic_ns() - int(3.2 * 1e9)
        bridge.rt_daemon._control_step(0.005)
        sf_after = bridge.get_safety_status()
        assert sf_after.watchdog_tripped is True
        assert sf_after.active_mode == ControlMode.HOLD_GRAVITY
        assert bridge.rt_daemon._pivot_last_guard_reason == "lease_heartbeat_timeout"
    finally:
        bridge.stop()


def test_tcp_pivot_v13_guarded_gripper_close_cases(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """TCP_PIVOT closes gripper under V13 tactile guard, stops on contact, and blocks when SEN0705 is offline."""
    monkeypatch.setenv("REBOT_ASSETS_ROOT", str(tmp_path))

    def _run_case(frame: TactileFrame, *, close_expected: bool, expect_blocked: bool) -> tuple[float, bool, bool]:
        prof = load_profile(_workstation_profile_path())
        tag = uuid.uuid4().hex[:6]
        rt = ReBotRTDaemon(
            prof,
            backend_override="mock",
            socket_path=tmp_path / f"rt_pv13_{tag}.sock",
            shm_prefix=f"t_pv13_{tag}",
            enable_keyboard_evdev=False,
        )
        rt.backend.connect()
        shm_tac = ShmTactileChannel(rt.robot_id, create=True, prefix=f"t_pv13_{tag}_tactile")
        rt.shm_tactile = shm_tac
        try:
            rt.tactile_guard.v13_enabled = True
            rt.tactile_guard.require_verified = True
            rt.backend.q = np.array(prof.primary_robot().home_joints_rad, dtype=np.float64)
            rt.backend.gripper_deg = float(prof.primary_robot().end_effector.open_deg)
            rt._gripper_cmd_deg = float(prof.primary_robot().end_effector.open_deg)
            rt.enable_motors()
            rt.acquire_lease("teleop_tcp_pivot", ControlMode.TCP_PIVOT)
            start_deg = float(rt._gripper_cmd_deg)
            assert rt.shm_tactile is not None
            for i in range(40):
                f_i = frame.model_copy(
                    update={
                        "seq": i + 1,
                        "monotonic_ns": time.monotonic_ns() if frame.monotonic_ns != 1 else 1,
                    }
                )
                rt.shm_tactile.write(f_i)
                rt._control_step(0.005)
                if i % 4 == 0:
                    rt.backend.gripper_deg = float(rt._gripper_cmd_deg)
            end_deg = float(rt._gripper_cmd_deg)
            blocked = bool(rt._pivot_gripper_blocked)
            estop = bool(rt._estop_latched)
            if close_expected:
                assert end_deg < start_deg - 10.0, (start_deg, end_deg, blocked)
            else:
                assert abs(end_deg - start_deg) < 0.05, (start_deg, end_deg, blocked)
            assert blocked is expect_blocked
            assert estop is False
            return end_deg, blocked, estop
        finally:
            rt.backend.disable(force=True)
            rt.stop()
            rt.shm_tactile = None
            shm_tac.close()
            shm_tac.unlink()

    # Case A: SEN0705 healthy, no contact -> closes smoothly under V13 torque/kp cap.
    _run_case(
        TactileFrame(robot_id="b601_rs_primary", sensor_ok=True, v13_verified=True, total_force_adc=0.0),
        close_expected=True,
        expect_blocked=False,
    )
    # Case B: SEN0705 detects contact >= 0.85 * L4 target -> stops closing cleanly without E-stop.
    spec_l4 = v13.LEVELS["L4_standard"]
    half_target = 0.45 * float(spec_l4["effective"][0])
    _run_case(
        TactileFrame(
            robot_id="b601_rs_primary",
            sensor_ok=True,
            v13_verified=True,
            left_force_adc=half_target,
            right_force_adc=half_target,
            total_force_adc=2.0 * half_target,
            peak_cell_adc=100.0,
        ),
        close_expected=False,
        expect_blocked=True,
    )
    # Case C: SEN0705 offline -> refuses to close unguarded and never E-stops.
    _run_case(
        TactileFrame(robot_id="b601_rs_primary", sensor_ok=False, v13_verified=False),
        close_expected=False,
        expect_blocked=True,
    )


def test_v13_pick_closes_past_tick1_holds_through_jitter_and_releases_lease_on_abort(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Real-profile V13 close advances continuously past tick 1, survives encoder jitter during lift/place, and releases lease before abort retreat."""
    monkeypatch.setenv("REBOT_ASSETS_ROOT", str(tmp_path))
    prof = load_profile(_workstation_profile_path())
    rcfg = prof.primary_robot()
    rcfg.calibration_status.gripper_stale = False
    rcfg.calibration_status.tactile_stale = False
    rcfg.calibration_status.gravity_stale = False
    rcfg.calibration_status.handeye_stale = False

    tag = uuid.uuid4().hex[:6]
    rt = ReBotRTDaemon(
        prof,
        backend_override="mock",
        socket_path=tmp_path / f"rt_v13pick_{tag}.sock",
        shm_prefix=f"t_v13pick_{tag}",
        enable_keyboard_evdev=False,
    )
    rt.backend.connect()
    shm_cmd = ShmCommandChannel(rt.robot_id, create=True, prefix=f"t_v13pick_{tag}_cmd")
    shm_tac = ShmTactileChannel(rt.robot_id, create=True, prefix=f"t_v13pick_{tag}_tactile")
    rt.shm_cmd = shm_cmd
    rt.shm_tactile = shm_tac
    try:
        rt.tactile_guard.v13_enabled = True
        rt.tactile_guard.require_verified = True
        rt.backend.q = np.array(rcfg.home_joints_rad, dtype=np.float64)
        rt.backend.gripper_deg = float(rcfg.end_effector.open_deg)
        rt._gripper_cmd_deg = float(rcfg.end_effector.open_deg)
        rt.enable_motors()
        assert rt.shm_cmd is not None and rt.shm_tactile is not None

        # 1. Verify multi-step closing with target=closed_deg (fixing the 285.65 deg freeze!)
        lease = rt.acquire_lease("grasp_pick_close", ControlMode.TRAJ_TRACK)
        spec_l4 = v13.LEVELS["L4_standard"]
        half_t = 0.48 * float(spec_l4["effective"][0])
        deg_hist: list[float] = []
        for i in range(18):
            touch = i >= 12
            tf = TactileFrame(
                robot_id=rt.robot_id,
                seq=i + 1,
                sensor_ok=True,
                v13_verified=True,
                left_force_adc=half_t if touch else 0.0,
                right_force_adc=half_t if touch else 0.0,
                total_force_adc=(2.0 * half_t) if touch else 0.0,
                peak_cell_adc=120.0 if touch else 0.0,
                monotonic_ns=time.monotonic_ns(),
            )
            rt.shm_tactile.write(tf)
            rt.shm_cmd.write(
                RTCommandPacket(
                    robot_id=rt.robot_id,
                    lease_id=lease.lease_id,
                    mode=ControlMode.TRAJ_TRACK,
                    q_des_rad=rt.backend.q.tolist(),
                    gripper_deg=float(rcfg.end_effector.closed_deg),
                    max_speed_rad_s=0.25,
                    armed=True,
                    tactile_guard_enabled=True,
                    tactile_force_tier="L4_standard",
                    heartbeat_seq=i + 1,
                    monotonic_ns=time.monotonic_ns(),
                )
            )
            rt._control_step(0.005)
            rt.backend.gripper_deg = float(rt._gripper_cmd_deg)
            deg_hist.append(float(rt._gripper_cmd_deg))

        assert deg_hist[10] < deg_hist[1] - 5.0, f"Gripper froze after tick 1! hist={deg_hist[:12]}"
        assert rt._v13_held == "L4_standard"

        # 2. Encoder elasticity jitter (+2.0 deg) during lift/place must NOT clear _v13_held!
        held_deg = float(rt._gripper_cmd_deg)
        rt.backend.gripper_deg = held_deg + 2.0
        rt.shm_cmd.write(
            RTCommandPacket(
                robot_id=rt.robot_id,
                lease_id=lease.lease_id,
                mode=ControlMode.TRAJ_TRACK,
                q_des_rad=rt.backend.q.tolist(),
                gripper_deg=float(rt.backend.gripper_deg),
                max_speed_rad_s=0.25,
                armed=True,
                tactile_guard_enabled=False,
                heartbeat_seq=100,
                monotonic_ns=time.monotonic_ns(),
            )
        )
        rt._control_step(0.005)
        assert rt._v13_held == "L4_standard"

        # 3. Explicit open command to open_deg MUST clear _v13_held cleanly.
        rt.shm_cmd.write(
            RTCommandPacket(
                robot_id=rt.robot_id,
                lease_id=lease.lease_id,
                mode=ControlMode.TRAJ_TRACK,
                q_des_rad=rt.backend.q.tolist(),
                gripper_deg=float(rcfg.end_effector.open_deg),
                max_speed_rad_s=0.25,
                armed=True,
                tactile_guard_enabled=False,
                heartbeat_seq=101,
                monotonic_ns=time.monotonic_ns(),
            )
        )
        rt._control_step(0.005)
        assert rt._v13_held == ""
        rt.release_lease(lease.lease_id)
    finally:
        rt.backend.disable(force=True)
        rt.stop()
        rt.shm_cmd = None
        rt.shm_tactile = None
        shm_cmd.close()
        shm_cmd.unlink()
        shm_tac.close()
        shm_tac.unlink()

    # 4. Abort-path lease cleanup: execute_tactile_pick MUST release grasp_pick_close BEFORE abort open/retreat!
    call_order: list[str] = []
    sent_grip_targets: list[float] = []
    held_holder = {"h": ""}

    class _FakeBridge:
        backend_name = "real"
        mock_sensors = False
        robot_id = rcfg.robot_id

        def read_joint_state(self) -> Any:
            return SimpleNamespace(
                q_act_rad=list(rcfg.home_joints_rad),
                gripper_deg=float(rcfg.end_effector.open_deg),
                tcp_pos_m=(0.25, 0.0, 0.12),
                tcp_quat_wxyz=(1.0, 0.0, 0.0, 0.0),
            )

        def get_safety_status(self) -> SafetyStatus:
            return SafetyStatus(robot_id=rcfg.robot_id, motors_enabled=True)

        def read_tactile(self) -> TactileFrame:
            return TactileFrame(robot_id=rcfg.robot_id, seq=1, sensor_ok=False, v13_verified=False)

        def read_camera(self, _cid: str) -> None:
            return None

        def acquire_motion_lease(self, holder: str, mode: ControlMode, **_kw: Any) -> Any:
            assert not held_holder["h"], f"Lease deadlock! '{holder}' requested while '{held_holder['h']}' held"
            held_holder["h"] = holder
            call_order.append(f"acquire:{holder}")
            return SimpleNamespace(lease_id="L_PICK", holder=holder, mode=mode)

        def release_motion_lease(self, lease_id: str | None = None) -> SafetyStatus:
            call_order.append(f"release:{held_holder['h']}")
            held_holder["h"] = ""
            return SafetyStatus(robot_id=rcfg.robot_id, motors_enabled=True)

        def send_rt_command(self, cmd: RTCommandPacket) -> None:
            sent_grip_targets.append(float(cmd.gripper_deg))

        def get_tactile_guard_status(self):
            return dict(ok=True,session_id="abort" if held_holder["h"] else None,phase="APPROACH",settled=False)

        def set_tactile_config(self, **_kw: Any) -> dict[str, Any]:
            return {"ok": True, "enabled": bool(_kw.get("enabled", False)), "session_id":"abort"}

        def stream_joint_trajectory(self, wps: Any, **kw: Any) -> dict[str, Any]:
            holder = str(kw.get("holder", ""))
            assert not held_holder["h"], f"Lease deadlock! stream '{holder}' while '{held_holder['h']}' held"
            call_order.append(f"stream:{holder}")
            return {"ok": True, "arrived": True}

    belief = BeliefStore(rcfg.robot_id)
    cup = DetectedObject(
        obj_id=1,
        label="cup",
        confidence=0.95,
        position_base_m=(0.25, 0.05, 0.06),
        size_3d_m=(0.065, 0.065, 0.09),
        fragility_hint="L4_standard",
    )
    belief.update_detections([cup])
    pctx = PluginExecutionContext(
        bridge=_FakeBridge(),
        belief=belief,
        profile=prof,
        vram=VramSlotManager(probe_gpu=False),
        execution_mode=ExecutionMode.REAL_AUTO,
    )
    r_plan = plan_grasp_candidates(pctx, {"target": "cup", "algorithm": "obb"})
    assert r_plan.ok is False  # mock_sensors=False with no depth correctly rejects

    # Seed valid grasp candidate directly and run tactile abort path.
    from rebot_contracts import GraspCandidate

    # Use a real IK-reachable pose from B601-RS workspace (0.40..0.44m, z=0.04..0.14m).
    g_cand = GraspCandidate(
        grasp_id="g_abort_test",
        pregrasp_pos_m=(0.4044, 0.0182, 0.1120),
        grasp_pos_m=(0.4409, 0.0167, 0.0409),
        retreat_pos_m=(0.4409, 0.0167, 0.1409),
        quat_wxyz=(0.62773, 0.57837, 0.37523, -0.36146),
        width_m=0.05,
        score=0.9,
        recommended_force_tier="L4_standard",
        planner_layer="obb",
    )
    belief.update_grasps([g_cand], g_cand, target_obj_id=1, target_label="cup")
    # Force require_pair abort path by making pre-check see online frame then fail inside loop.
    seq_calls = {"n": 0}

    def _flaky_tactile() -> TactileFrame:
        seq_calls["n"] += 1
        if seq_calls["n"] == 1:
            return TactileFrame(robot_id=rcfg.robot_id, seq=1, sensor_ok=True, v13_verified=True)
        if seq_calls["n"] == 2:
            return TactileFrame(robot_id=rcfg.robot_id, seq=2, sensor_ok=True, v13_verified=True)
        return TactileFrame(robot_id=rcfg.robot_id, seq=3, sensor_ok=True, v13_verified=True, slip_detected=True)

    pctx.bridge.read_tactile = _flaky_tactile  # type: ignore[attr-defined]
    pctx.bridge.tare_tactile = lambda **kwargs: {"ok": False, "error": "offline"}
    failed_tare = execute_tactile_pick(pctx, {"target": "cup", "grasp_id": "g_abort_test"})
    assert failed_tare.error == "tare_failed"
    assert "acquire:grasp_pick_close" not in call_order
    seq_calls["n"] = 0
    pctx.bridge.tare_tactile = lambda **kwargs: {"ok": True}
    r_pick = execute_tactile_pick(pctx, {"target": "cup", "grasp_id": "g_abort_test"})
    # Close-phase slip_detected=True at zero force must NOT false-abort as tactile_slip;
    # instead it exits cleanly as contact_unconfirmed, releases lease before abort retreat, and never lifts.
    assert r_pick.ok is False and r_pick.error == "contact_unconfirmed"
    assert "release:grasp_pick_close" in call_order
    assert "stream:grasp_pick_abort" in call_order
    assert call_order.index("release:grasp_pick_close") < call_order.index("stream:grasp_pick_abort")
    # Lease acquisition first holds measured opening. Only then may closing begin.
    assert sent_grip_targets[0] == pytest.approx(float(rcfg.end_effector.open_deg))
    assert sent_grip_targets[1] == pytest.approx(float(rcfg.end_effector.closed_deg)), sent_grip_targets[:8]


def test_vision_grasp_execute_fails_fast_on_gripper_stale(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """vision_grasp_execute blocks immediately on real hardware with gripper_stale BEFORE moving arm."""
    cfg_file = tmp_path / "vg.json"
    monkeypatch.setattr("rebot_core.vision_grasp_config.default_vision_grasp_config_path", lambda: cfg_file)
    tag = uuid.uuid4().hex[:6]
    ctx = ReBotGatewayContext(
        _workstation_profile_path(),
        backend="mock",
        mock_sensors=True,
        embedded=True,
        enable_evdev=False,
        recordings_dir=tmp_path / "mcap",
        shm_prefix=f"t_vgst_{tag}",
        socket_path=tmp_path / f"rt_vgst_{tag}.sock",
    )
    ctx.start()
    ctx.world_watcher.stop()
    try:
        ctx.profile.primary_robot().calibration_status.gripper_stale = True
        ctx.bridge.backend_name = "real"
        move_called = {"n": 0}
        orig_move = ctx.vision_grasp_move_observe_and_detect

        def _spy_move(*args: Any, **kwargs: Any) -> dict[str, Any]:
            move_called["n"] += 1
            return orig_move(*args, **kwargs)

        monkeypatch.setattr(ctx, "vision_grasp_move_observe_and_detect", _spy_move)
        res = ctx.vision_grasp_execute({"move_to_observe_first": True}, execution_mode=ExecutionMode.REAL_AUTO)
        assert res["ok"] is False
        assert res["error"] == "stale_calibration:gripper"
        assert res["stale_calibrations"] == ["gripper"]
        assert move_called["n"] == 0
        assert res["vision_grasp_session"]["stale_calibrations"] == ["gripper"]
    finally:
        ctx.bridge.backend_name = "mock"
        ctx.stop()


def test_obb_oblique_camera_hollow_cup_and_diagnostics() -> None:
    """OBB recovers oblique (>55 deg) & hollow-rim cups from real depth, and emits explicit diagnostics out-of-bounds."""
    w, h = 320, 240
    # 1. Oblique camera tilted 72 deg from world vertical looking forward-down at (0.33, 0.0, 0.12)
    tilt = math.radians(72.0)
    R_cam2base = np.array(
        [
            [0.0, -math.cos(tilt), math.sin(tilt)],
            [-1.0, 0.0, 0.0],
            [0.0, -math.sin(tilt), -math.cos(tilt)],
        ],
        dtype=np.float64,
    )
    t_cam2base = np.eye(4, dtype=np.float64)
    t_cam2base[:3, :3] = R_cam2base
    t_cam2base[:3, 3] = np.array([0.05, 0.0, 0.22], dtype=np.float64)
    meta = CameraFrameMeta(
        cam_id="wrist_rgbd",
        width=w,
        height=h,
        fx=300.0,
        fy=300.0,
        cx=160.0,
        cy=120.0,
        depth_valid_min_m=0.05,
        depth_valid_max_m=1.2,
        t_cam2base_flat16=t_cam2base.flatten().tolist(),
    )
    obj = DetectedObject(
        obj_id=1,
        label="cup",
        confidence=0.9,
        bbox_xyxy=(130.0, 90.0, 190.0, 150.0),
        position_base_m=(0.30, 0.0, 0.06),
        size_3d_m=(0.07, 0.07, 0.09),
        fragility_hint="L2_fragile",
    )
    mask = np.zeros((h, w), dtype=bool)
    mask[95:145, 135:185] = True

    # Solid depth patch -> oblique top-down fallback fires!
    depth_solid = np.full((h, w), np.nan, dtype=np.float32)
    depth_solid[mask] = 0.30
    diag1: dict[str, Any] = {}
    cands_obl = estimate_obb_grasps(obj, depth_m=depth_solid, seg_mask=mask, meta=meta, diag_out=diag1)
    assert len(cands_obl) >= 1
    assert diag1.get("used_oblique_topdown_fallback") is True

    # Hollow interior (all NaN inside mask) + valid rim outside mask -> rim dilation recovers real depth!
    depth_hollow = np.full((h, w), np.nan, dtype=np.float32)
    depth_hollow[92:148, 132:188] = 0.30
    depth_hollow[mask] = np.nan
    diag2: dict[str, Any] = {}
    cands_rim = estimate_obb_grasps(obj, depth_m=depth_hollow, seg_mask=mask, meta=meta, diag_out=diag2)
    assert len(cands_rim) >= 1
    assert diag2.get("used_rim_dilate") is True

    # Out-of-workspace cup emits explicit diagnostic reason instead of silent empty message.
    t_far = np.eye(4, dtype=np.float64)
    t_far[:3, :3] = np.diag([1.0, -1.0, -1.0])
    t_far[:3, 3] = np.array([0.88, 0.0, 0.35], dtype=np.float64)
    meta_far = meta.model_copy(update={"t_cam2base_flat16": t_far.flatten().tolist()})
    prof = load_profile(_mock_profile_path())
    belief = BeliefStore(prof.primary_robot().robot_id)
    belief.update_detections([obj.model_copy(update={"position_base_m": (0.88, 0.0, 0.05)})])
    ctx = PluginExecutionContext(
        bridge=SimpleNamespace(
            backend_name="mock",
            mock_sensors=False,
            read_camera=lambda _cid: (np.zeros((h, w, 3), dtype=np.uint8), depth_solid, meta_far),
            read_joint_state=lambda: None,
        ),
        belief=belief,
        profile=prof,
        vram=VramSlotManager(probe_gpu=False),
        execution_mode=ExecutionMode.REAL_AUTO,
    )
    res_empty = plan_grasp_candidates(ctx, {"target": "cup", "algorithm": "obb"})
    assert res_empty.ok is False and res_empty.error == "no_grasp_candidates"
    assert "workspace_bounds" in res_empty.data["diagnostic"]


def test_v13_slip_monitor_second_finger_engagement_no_false_slip() -> None:
    """Second-finger contact after initial single-finger touch must NOT fire false CoP slip against empty sentinel."""
    mon = v13.SlipMonitor()
    # Frame 1: left finger touches first, right finger is still at empty default CoP (1.5, 3.5)
    f1 = TactileFrame(
        seq=1,
        sensor_ok=True,
        v13_verified=True,
        left_force_adc=220.0,
        right_force_adc=0.0,
        total_force_adc=220.0,
        cop_left_rc=(1.5, 2.0),
        cop_right_rc=(1.5, 3.5),
    )
    assert mon.update(f1) is False

    # Frames 2-4: right finger engages at tip (1.2, 1.1) — far from sentinel col 3.5!
    for idx, rf in enumerate((40.0, 100.0, 180.0), start=2):
        fi = TactileFrame(
            seq=idx,
            sensor_ok=True,
            v13_verified=True,
            left_force_adc=210.0,
            right_force_adc=rf,
            total_force_adc=210.0 + rf,
            cop_left_rc=(1.5, 2.0),
            cop_right_rc=(1.2, 1.1),
        )
        assert mon.update(fi) is False

    # Frames 5-6: once BOTH fingers are engaged, real CoP shift >= 0.45 for 2 ticks MUST trigger slip
    f_shift = TactileFrame(
        seq=5,
        sensor_ok=True,
        v13_verified=True,
        left_force_adc=210.0,
        right_force_adc=180.0,
        total_force_adc=390.0,
        cop_left_rc=(2.1, 2.0),
        cop_right_rc=(1.2, 1.1),
    )
    assert mon.update(f_shift) is False
    assert mon.update(f_shift.model_copy(update={"seq": 6})) is True

    # Force drop <= 0.8 * ref for 2 ticks on dual contact MUST also trigger slip
    mon2 = v13.SlipMonitor()
    f_hold = TactileFrame(
        seq=10,
        sensor_ok=True,
        v13_verified=True,
        left_force_adc=500.0,
        right_force_adc=500.0,
        total_force_adc=1000.0,
        cop_left_rc=(1.5, 1.5),
        cop_right_rc=(1.5, 1.5),
    )
    assert mon2.update(f_hold) is False
    f_drop = f_hold.model_copy(update={"seq": 11, "left_force_adc": 380.0, "right_force_adc": 380.0, "total_force_adc": 760.0})
    assert mon2.update(f_drop) is False
    assert mon2.update(f_drop.model_copy(update={"seq": 12})) is True


def test_v13_pick_centering_peak_limited_and_anti_crush_no_estop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """TRAJ_TRACK V13 gate centers mild asymmetry, settles peak-limited dual contact, relieves peak spikes, and avoids E-Stop traps."""
    monkeypatch.setenv("REBOT_ASSETS_ROOT", str(tmp_path))
    prof = load_profile(_workstation_profile_path())
    rcfg = prof.primary_robot()
    tag = uuid.uuid4().hex[:6]
    rt = ReBotRTDaemon(
        prof,
        backend_override="mock",
        socket_path=tmp_path / f"rt_v13ctr_{tag}.sock",
        shm_prefix=f"t_v13ctr_{tag}",
        enable_keyboard_evdev=False,
    )
    rt.backend.connect()
    shm_cmd = ShmCommandChannel(rt.robot_id, create=True, prefix=f"t_v13ctr_{tag}_cmd")
    shm_tac = ShmTactileChannel(rt.robot_id, create=True, prefix=f"t_v13ctr_{tag}_tactile")
    rt.shm_cmd = shm_cmd
    rt.shm_tactile = shm_tac
    try:
        rt.tactile_guard.v13_enabled = True
        rt.tactile_guard.require_verified = True
        rt.backend.q = np.array(rcfg.home_joints_rad, dtype=np.float64)
        rt.backend.gripper_deg = 120.0
        rt._gripper_cmd_deg = 120.0
        rt.enable_motors()
        assert rt.shm_cmd is not None and rt.shm_tactile is not None
        lease = rt.acquire_lease("grasp_pick_close", ControlMode.TRAJ_TRACK)
        seq = 0

        def _step_tac(
            *,
            left: float = 0.0,
            right: float = 0.0,
            peak: float = 0.0,
            sensor_ok: bool = True,
            verified: bool = True,
            slip: bool = False,
            target_deg: float = float(rcfg.end_effector.closed_deg),
        ) -> float:
            nonlocal seq
            seq += 1
            rt.shm_tactile.write(
                TactileFrame(
                    robot_id=rt.robot_id,
                    seq=seq,
                    sensor_ok=sensor_ok,
                    v13_verified=verified,
                    left_force_adc=left,
                    right_force_adc=right,
                    total_force_adc=left + right,
                    peak_cell_adc=peak,
                    slip_detected=slip,
                    monotonic_ns=time.monotonic_ns(),
                )
            )
            rt.shm_cmd.write(
                RTCommandPacket(
                    robot_id=rt.robot_id,
                    lease_id=lease.lease_id,
                    mode=ControlMode.TRAJ_TRACK,
                    q_des_rad=rt.backend.q.tolist(),
                    gripper_deg=target_deg,
                    max_speed_rad_s=0.25,
                    armed=True,
                    tactile_guard_enabled=True,
                    tactile_force_tier="L4_standard",
                    heartbeat_seq=seq,
                    monotonic_ns=time.monotonic_ns(),
                )
            )
            rt._control_step(0.005)
            rt.backend.gripper_deg = float(rt._gripper_cmd_deg)
            return float(rt._gripper_cmd_deg)

        # (a) First single-finger touch triggers instant touch-brake (zero spring overshoot),
        #     then next frame enters TOUCH_ALIGN and gently self-centers WITHOUT E-Stop.
        g0 = float(rt._gripper_cmd_deg)
        g_brake = _step_tac(left=250.0, right=0.0, peak=120.0)
        assert g_brake == pytest.approx(g0)
        assert rt.tactile_guard.phase == "TOUCH_ALIGN"
        assert not rt._estop_latched
        g_center = _step_tac(left=250.0, right=0.0, peak=120.0)
        assert g_center < g0
        assert not rt._estop_latched
        assert rt._v13_held == ""

        # (b) Second finger engages at peak-limited dual contact (total=1800, peak=1080 >= 0.8*1300) -> settles into HOLDING after 3 frames
        for _ in range(3):
            g_hold = _step_tac(left=950.0, right=850.0, peak=1080.0)
        assert rt._v13_held == "L4_standard"
        assert not rt._estop_latched
        assert g_hold == pytest.approx(g_center)

        # (c) Single-frame serial glitch during lift (TRAJ_TRACK) must NOT clear _v13_held or E-Stop
        _step_tac(sensor_ok=False, verified=False)
        assert rt._v13_held == "L4_standard"
        assert not rt._estop_latched

        # (d) Removing object while hovering in HOLD_GRAVITY clears _v13_held cleanly WITHOUT E-Stop
        rt.release_lease(lease.lease_id)
        for _ in range(12):
            seq += 1
            rt.shm_tactile.write(
                TactileFrame(
                    robot_id=rt.robot_id,
                    seq=seq,
                    sensor_ok=True,
                    v13_verified=True,
                    monotonic_ns=time.monotonic_ns(),
                )
            )
            rt._control_step(0.005)
        assert rt._v13_held == ""
        assert not rt._estop_latched

        # (e) Peak overshoot during closing triggers bounded +0.4 deg bidirectional anti-crush relief WITHOUT E-Stop
        lease = rt.acquire_lease("grasp_pick_close", ControlMode.TRAJ_TRACK)
        g_pre_relief = float(rt._gripper_cmd_deg)
        g_relieved = _step_tac(left=900.0, right=900.0, peak=1340.0)
        assert g_relieved == pytest.approx(g_pre_relief + 0.4, abs=0.05)
        assert not rt._estop_latched

        # (f) Sustained unilateral contact (left=1000, right=0) centers smoothly / transitions safely WITHOUT E-Stop
        g_asym = _step_tac(left=1000.0, right=0.0, peak=500.0)
        assert g_asym <= g_relieved + 0.05
        assert not rt._estop_latched
        rt.release_lease(lease.lease_id)
    finally:
        rt.backend.disable(force=True)
        rt.stop()
        rt.shm_cmd = None
        rt.shm_tactile = None
        shm_cmd.close()
        shm_cmd.unlink()
        shm_tac.close()
        shm_tac.unlink()


def test_v13_execute_pick_peak_limited_success_and_rich_abort_diagnostics(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """execute_tactile_pick settles peak-limited dual contact, holds closed_target on retreat, and reports rich diagnostics on abort."""
    from rebot_contracts import GraspCandidate

    monkeypatch.setenv("REBOT_ASSETS_ROOT", str(tmp_path))
    prof = load_profile(_workstation_profile_path())
    rcfg = prof.primary_robot()
    rcfg.calibration_status.gripper_stale = False
    rcfg.calibration_status.tactile_stale = False
    rcfg.calibration_status.gravity_stale = False
    rcfg.calibration_status.handeye_stale = False

    def _make_ctx(tac_fn: Any) -> tuple[PluginExecutionContext, list[float]]:
        retreat_grips: list[float] = []

        class _Bridge:
            backend_name = "real"
            mock_sensors = False
            robot_id = rcfg.robot_id

            def read_joint_state(self) -> Any:
                return SimpleNamespace(
                    q_act_rad=list(rcfg.home_joints_rad),
                    gripper_deg=118.5,
                    tcp_pos_m=(0.25, 0.0, 0.12),
                    tcp_quat_wxyz=(1.0, 0.0, 0.0, 0.0),
                )

            def get_safety_status(self) -> SafetyStatus:
                return SafetyStatus(robot_id=rcfg.robot_id, motors_enabled=True)

            def read_tactile(self) -> TactileFrame:
                return tac_fn()

            def read_camera(self, _cid: str) -> None:
                return None

            def acquire_motion_lease(self, holder: str, mode: ControlMode, **_kw: Any) -> Any:
                self.holding = holder == "grasp_pick_close"
                return SimpleNamespace(lease_id="L_TEST", holder=holder, mode=mode)

            def release_motion_lease(self, _lease_id: str | None = None) -> SafetyStatus:
                return SafetyStatus(robot_id=rcfg.robot_id, motors_enabled=True)

            def send_rt_command(self, _cmd: RTCommandPacket) -> None:
                return None

            holding = False

            def get_tactile_guard_status(self):
                if not self.holding:
                    return dict(ok=True, session_id=None, v13_held="", phase="APPROACH")
                # Simulate the upstream L0 verdict, not a second threshold decision in the skill.
                sample=tac_fn()
                return dict(ok=True,session_id="peak",v13_held="L4_standard",phase="HOLDING",
                            settled=True,peak_limited=True,eccentric_warning=sample.right_force_adc==0)

            def set_tactile_config(self, **_kw: Any) -> dict[str, Any]:
                return {"ok": True, "enabled": bool(_kw.get("enabled", False)), "session_id":"peak"}

            def stream_joint_trajectory(self, _wps: Any, **kw: Any) -> dict[str, Any]:
                if str(kw.get("holder", "")) in ("grasp_pick", "grasp_pick_return") and kw.get("tactile_guard_enabled"):
                    retreat_grips.append(float(kw.get("gripper_deg", -1.0)))
                return {"ok": True, "arrived": True}

        belief = BeliefStore(rcfg.robot_id)
        cup = DetectedObject(
            obj_id=1,
            label="toy",
            confidence=0.95,
            position_base_m=(0.44, 0.02, 0.04),
            size_3d_m=(0.05, 0.05, 0.06),
            fragility_hint="L4_standard",
        )
        g_cand = GraspCandidate(
            grasp_id="g_peak_test",
            pregrasp_pos_m=(0.4044, 0.0182, 0.1120),
            grasp_pos_m=(0.4409, 0.0167, 0.0409),
            retreat_pos_m=(0.4409, 0.0167, 0.1409),
            quat_wxyz=(0.62773, 0.57837, 0.37523, -0.36146),
            width_m=0.05,
            score=0.9,
            recommended_force_tier="L4_standard",
            planner_layer="obb",
        )
        belief.update_detections([cup])
        belief.update_grasps([g_cand], g_cand, target_obj_id=1, target_label="toy")
        pctx = PluginExecutionContext(
            bridge=_Bridge(),
            belief=belief,
            profile=prof,
            vram=VramSlotManager(probe_gpu=False),
            execution_mode=ExecutionMode.REAL_AUTO,
        )
        return pctx, retreat_grips

    # 1. Peak-limited dual contact succeeds and retreats with held gripper angle (118.5 deg, NOT closed_deg=0.22)
    seq_ok = {"n": 0}

    def _tac_peak_ok() -> TactileFrame:
        seq_ok["n"] += 1
        return TactileFrame(
            robot_id=rcfg.robot_id,
            seq=seq_ok["n"],
            sensor_ok=True,
            v13_verified=True,
            left_force_adc=900.0,
            right_force_adc=850.0,
            total_force_adc=1750.0,
            peak_cell_adc=1080.0,
            monotonic_ns=time.monotonic_ns(),
        )

    ctx_ok, retreat_grips = _make_ctx(_tac_peak_ok)
    r_ok = execute_tactile_pick(ctx_ok, {"target": "toy", "grasp_id": "g_peak_test", "return_to_observe": False})
    assert r_ok.ok is True
    assert r_ok.data["close_reason"] == "verified_peak_limited_dual_contact"
    assert retreat_grips and retreat_grips[0] == pytest.approx(118.5)
    ctx_ok.belief.set_held_object(None)  # A stale UI cannot authorize releasing a live RT hold.
    repeated = execute_tactile_pick(ctx_ok, {"target": "toy", "grasp_id": "g_peak_test"})
    assert not repeated.ok and repeated.error == "object_held"

    # 2. Eccentric peak-limited contact (irregular toy) succeeds cleanly instead of aborting asymmetric_contact
    seq_asym = {"n": 0}

    def _tac_asym() -> TactileFrame:
        seq_asym["n"] += 1
        return TactileFrame(
            robot_id=rcfg.robot_id,
            seq=seq_asym["n"],
            sensor_ok=True,
            v13_verified=True,
            left_force_adc=1050.0,
            right_force_adc=0.0,
            total_force_adc=1050.0,
            peak_cell_adc=1080.0,
            monotonic_ns=time.monotonic_ns(),
        )

    ctx_asym, _ = _make_ctx(_tac_asym)
    r_asym = execute_tactile_pick(ctx_asym, {"target": "toy", "grasp_id": "g_peak_test", "force_tier": "L4_standard", "return_to_observe": False})
    assert r_asym.ok is True
    assert r_asym.data["close_reason"] == "verified_eccentric_contact"

    # 3. Unverified sensor / offline during close still aborts safely
    def _tac_unver() -> TactileFrame:
        return TactileFrame(robot_id=rcfg.robot_id, seq=1, sensor_ok=True, v13_verified=False, monotonic_ns=time.monotonic_ns())

    ctx_unver, _ = _make_ctx(_tac_unver)
    r_unver = execute_tactile_pick(ctx_unver, {"target": "toy", "grasp_id": "g_peak_test", "return_to_observe": False})
    assert r_unver.ok is False and r_unver.error == "tactile_unavailable"
