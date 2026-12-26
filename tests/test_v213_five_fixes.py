"""Regression tests for the 5 reBot Hub fixes + RGB-D ObjectMeshScanner."""

from __future__ import annotations

import json
import time
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pytest

from rebot_contracts import (
    ControlMode,
    ExecutionMode,
    JointState,
    RTCommandPacket,
    TactileFrame,
    get_hub_root,
    load_profile,
    v13,
)
from rebot_core.belief_store import BeliefStore
from rebot_core.object_mesh_scanner import ObjectMeshScanner
from rebot_core.world_watcher import WorldWatcher
from rebot_rt_daemon.daemon import ReBotRTDaemon
from rebot_rt_daemon.stepless_guard import SteplessSession
from rebot_rt_daemon.tactile_guard import TactileGraspGuard


def _profile():
    return load_profile(get_hub_root() / "configs" / "profiles" / "b601_rs_workstation.yaml")


def _tactile(seq: int, left: float = 0.0, right: float = 0.0, peak: float = 0.0, err: str = "", slip: bool = False):
    return TactileFrame(
        seq=seq,
        sensor_ok=not bool(err),
        pair_valid=not bool(err),
        sample_fresh=True,
        v13_verified=True,
        calibration_tag=v13.TAG,
        sensor_error=err,
        monotonic_ns=time.monotonic_ns(),
        left_force_adc=left,
        right_force_adc=right,
        total_force_adc=left + right,
        peak_cell_adc=peak,
        slip_detected=slip,
    )


def test_tactile_zero_routes_to_calib_card_and_panel(tmp_path):
    from rebot_agent.orchestrator import ReBotAgentOrchestrator
    from rebot_core import HubRuntimeBridge, PluginRegistry, VramSlotManager

    prof = _profile()
    belief = BeliefStore(robot_id=prof.primary_robot().robot_id)
    bridge = NS(
        robot_id=prof.primary_robot().robot_id,
        backend_name="mock",
        mock_sensors=True,
        read_joint_state=lambda: JointState(),
        read_tactile=lambda: _tactile(1),
        get_safety_status=lambda: NS(motors_enabled=False, estop_latched=False, m6_fault_latched=False),
    )
    orch = ReBotAgentOrchestrator(
        engine=NS(),
        bridge=bridge,
        belief=belief,
        profile=prof,
        registry=PluginRegistry(),
        vram=VramSlotManager(12.0),
    )
    res = orch.handle_chat("[skill:auto_tactile_zero_calib]", execution_mode=ExecutionMode.REAL_DRY_RUN)
    assert res.approval_card is not None
    assert res.approval_card.card_type == "TactileCalibCard"
    assert res.extra.get("open_panel") == "calib"
    assert res.extra.get("calib_focus") == "tactile"
    assert res.proposed_graph is None


def test_world_watcher_defaults_disabled_and_clears_on_deactivate():
    prof = _profile()
    belief = BeliefStore(robot_id=prof.primary_robot().robot_id)
    tick_calls = []
    ww = WorldWatcher(
        registry=NS(execute_plugin=lambda *a, **kw: pytest.fail("Should not call YOLO while disabled")),
        bridge=NS(read_joint_state=lambda: JointState(), read_camera=lambda *a, **kw: None, mock_sensors=True),
        belief=belief,
        profile=prof,
        vram=NS(),
        on_tick=lambda: tick_calls.append(1),
    )
    assert ww.status_dict()["enabled"] is False
    ww.scan_once(force=False)
    assert ww.status_dict()["paused_reason"] == "on_demand_idle"

    ww.activate_for("vision_grasp", trigger_scan=False)
    assert ww.status_dict()["enabled"] is True
    assert ww.status_dict()["owner"] == "vision_grasp"

    ww.deactivate(clear_belief=True)
    assert ww.status_dict()["enabled"] is False
    assert belief.detected_objects == []
    assert belief.grasp_candidates == []
    assert len(tick_calls) >= 1


def test_slip_monitor_clears_on_idle_noise():
    mon = v13.SlipMonitor()
    t0 = 1_000_000_000
    f_load = TactileFrame(
        seq=1, sensor_ok=True, pair_valid=True, sample_fresh=True,
        monotonic_ns=t0, left_force_adc=400.0, right_force_adc=400.0,
        total_force_adc=800.0, peak_cell_adc=150.0,
    )
    assert mon.observe_pair(f_load, changed=True) is False
    # Drop to zero -> triggers slip edge
    f_drop = TactileFrame(
        seq=2, sensor_ok=True, pair_valid=True, sample_fresh=True,
        monotonic_ns=t0 + 20_000_000, left_force_adc=5.0, right_force_adc=6.0,
        total_force_adc=11.0, peak_cell_adc=4.0,
    )
    assert mon.observe_pair(f_drop, changed=True) is True
    # Sustained idle noise (<25 single/peak, <35 total) for >250ms clears latched slip
    cleared = False
    for i in range(3, 25):
        f_idle = TactileFrame(
            seq=i, sensor_ok=True, pair_valid=True, sample_fresh=True,
            monotonic_ns=t0 + i * 20_000_000, left_force_adc=5.0, right_force_adc=6.0,
            total_force_adc=11.0, peak_cell_adc=4.0,
        )
        cleared = not mon.observe_pair(f_idle, changed=True)
    assert cleared is True


def test_tactile_guard_caps_anti_crush_and_tightens_on_force_sag():
    g = TactileGraspGuard("L4_standard", closed_deg=0.0, open_deg=273.7)
    g.v13_enabled = g.require_verified = True
    g.phase = "HOLDING"
    g._settled_ticks = 3
    g._hold_ref_force = 2000.0
    base_ns = time.monotonic_ns() - 50_000_000
    # Anti-crush relief capped at +0.4 deg per step, max 5 steps in HOLDING (2.0 deg total)
    deg = 160.0
    for i in range(1, 10):
        f = TactileFrame(
            seq=i, sensor_ok=True, pair_valid=True, sample_fresh=True, v13_verified=True,
            calibration_tag=v13.TAG, monotonic_ns=base_ns + i * 1_000_000,
            left_force_adc=3000.0, right_force_adc=3000.0, total_force_adc=6000.0,
            peak_cell_adc=1300.0,
        )
        dec = g.step(f, deg, holding_in_air=True, allow_centering=True)
        deg = dec.gripper_deg_cmd
    assert deg == pytest.approx(162.0, abs=1e-4)

    # Force sag triggers bounded micro-tighten (not drop)
    f_sag = TactileFrame(
        seq=20, sensor_ok=True, pair_valid=True, sample_fresh=True, v13_verified=True,
        calibration_tag=v13.TAG, monotonic_ns=base_ns + 20_000_000,
        left_force_adc=600.0, right_force_adc=600.0, total_force_adc=1200.0,
        peak_cell_adc=350.0,
    )
    dec_t = g.step(f_sag, deg, holding_in_air=True, allow_centering=True)
    assert dec_t.reason == "slip_tighten"
    assert dec_t.gripper_deg_cmd < deg


def test_stepless_survives_transient_pair_skew_in_holding():
    s = SteplessSession("sess1", "L4_standard", 0.0, 273.7)
    s.phase = "HOLDING"
    s.settled = 3
    s.goal = 160.0
    s.last_ns = time.monotonic_ns() - 25_000_000
    s.last_seq = 5
    f_skew = TactileFrame(
        seq=6, sensor_ok=False, pair_valid=False, sample_fresh=True, v13_verified=True,
        calibration_tag=v13.TAG, sensor_error="pair_skew", monotonic_ns=time.monotonic_ns(),
    )
    out = s.tick(f_skew, 160.0, 168.0, 0.8, enable=True)
    assert s.phase == "HOLDING"
    assert out == 160.0


def test_rt_safe_home_clears_stale_inhibit_on_empty_jaw_and_free_air_450(tmp_path, monkeypatch):
    monkeypatch.setenv("REBOT_ASSETS_ROOT", str(tmp_path))
    prof = _profile()
    rt = ReBotRTDaemon(prof, backend_override="mock", socket_path=tmp_path / "rt.sock", enable_keyboard_evdev=False)
    rt.backend.connect()
    try:
        rt.enable_motors()
        rt.tactile_guard.v13_enabled = rt.tactile_guard.require_verified = True
        rt.backend.q[:] = 0.0
        rt.backend.gripper_deg = rt._gripper_cmd_deg = 220.0

        # 1. Palm free-air 450 deg/s slew rate allowed in VISUAL_SERVO
        lease = rt.acquire_lease("palm_follow_v14", ControlMode.VISUAL_SERVO)
        q = rt.backend.read_feedback().q_act.tolist()
        sample = _tactile(1, 0.0, 0.0, 0.0)
        pkt = RTCommandPacket(
            robot_id=rt.robot_id,
            lease_id=lease.lease_id,
            mode=ControlMode.VISUAL_SERVO,
            q_des_rad=q,
            dq_des_rad_s=[0.0] * 6,
            gripper_deg=120.0,
            gripper_max_rate_deg_s=450.0,
            max_speed_rad_s=1.0,
            tactile_guard_enabled=True,
            tactile_force_tier="L4_standard",
            armed=True,
        )
        rt.shm_tactile = NS(read=lambda: sample)
        rt.shm_cmd = NS(read=lambda: pkt)
        rt._last_cmd_rx_mono = time.monotonic()
        rt._control_step(0.01)
        # 450 deg/s * 0.01s = 4.5 deg step (faster than old 280 deg/s = 2.8 deg cap)
        assert (220.0 - rt._gripper_cmd_deg) >= 3.8
        rt.release_lease(lease.lease_id)

        # 2. Stale _v13_close_inhibited clears automatically when Safe Home sees empty jaw
        rt._v13_held = ""
        rt._v13_close_inhibited = True
        rt._v13_last_block_reason = "v13_contact_lost"
        empty_idle = _tactile(2, 3.0, 4.0, 2.0, slip=True)
        rt.shm_tactile = NS(read=lambda: empty_idle)
        rt.request_safe_home(disable_on_done=False)
        assert rt._v13_close_inhibited is False
        assert rt._home_gripper_blocked is False
        rt._control_step(0.005)
        assert rt._home_gripper_blocked is False
    finally:
        rt.backend.disable(force=True)
        rt.stop()


def test_object_mesh_scanner_multiview_and_single_fast(tmp_path):
    scanner = ObjectMeshScanner(output_dir=tmp_path)
    h, w = 120, 160
    fx = fy = 150.0
    cx, cy = w / 2.0, h / 2.0

    # Synthetic 6cm x 6cm x 8cm box centered at (0, 0, 0.35) in camera frame
    rgb = np.full((h, w, 3), 180, dtype=np.uint8)
    depth = np.full((h, w), 0.35, dtype=np.float32)
    mask = np.zeros((h, w), dtype=np.uint8)
    mask[42:78, 62:98] = 255

    T_ident = np.eye(4, dtype=np.float64)
    T_ident[2, 3] = 0.05
    meta = NS(fx=fx, fy=fy, cx=cx, cy=cy, width=w, height=h, t_cam2base_flat16=T_ident.reshape(-1).tolist())

    c1 = scanner.capture_frame(rgb, depth, meta, target_label="box", mask_u8=mask, table_z_m=0.0)
    assert c1["captured_views"] == 1
    assert c1["view_points"] > 100

    # Second slightly shifted view for multiview fusion
    T_shift = T_ident.copy()
    T_shift[0, 3] = 0.004
    meta2 = NS(fx=fx, fy=fy, cx=cx, cy=cy, width=w, height=h, t_cam2base_flat16=T_shift.reshape(-1).tolist())
    c2 = scanner.capture_frame(rgb, depth, meta2, target_label="box", mask_u8=mask, table_z_m=0.0)
    assert c2["captured_views"] == 2

    built_mv = scanner.build_mesh("my_test_box", mode="multiview", table_z_m=0.0)
    assert built_mv["ok"] is True
    assert Path(built_mv["obj_path"]).is_file()
    assert Path(built_mv["ply_path"]).is_file()
    assert built_mv["triangles"] >= 12
    assert json.loads((tmp_path / "my_test_box.scan.json").read_text())["name"] == "my_test_box"

    built_sf = scanner.build_mesh("my_fast_box", mode="single_fast", table_z_m=0.0)
    assert built_sf["ok"] is True
    assert built_sf["extents_cm"][0] > 1.0
    assert Path(built_sf["obj_path"]).is_file()
