"""Regression tests for v2.16:
1. L0 RT daemon & Gateway calibration gripper jog unlock (0..320 deg) with open-torque guard
   and HOLD_GRAVITY preservation, while normal operations stay strictly clamped to [closed_deg, open_deg].
2. Independent cup-grasping XYZ compensation ([-15, 0, +15] mm) + SideCup 1:1 original alignment
   (radial_bias_m=-0.010, sensor_pad_offset_m=0.0171, no straight-down tilt inversion) and strict
   cup vs non-cup isolation.
"""

from __future__ import annotations

import inspect
import json
import math
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

HUB_ROOT = Path(__file__).resolve().parents[1]


def _make_mock_rt(tmp_path: Path, *, closed_deg: float = 0.0, open_deg: float = 273.83):
    from rebot_contracts import ShmCommandChannel
    from rebot_contracts.profile import load_profile
    from rebot_rt_daemon.daemon import ReBotRTDaemon

    profile = load_profile(HUB_ROOT / "configs/profiles/b601_rs_workstation.yaml")
    robot = profile.primary_robot()
    robot.backend = "mock"
    robot.end_effector.closed_deg = closed_deg
    robot.end_effector.open_deg = open_deg
    prefix = f"v216_{time.monotonic_ns()}"
    rt = ReBotRTDaemon(
        profile,
        socket_path=tmp_path / "rt_test.sock",
        shm_prefix=prefix,
        enable_keyboard_evdev=False,
    )
    rt.shm_cmd = ShmCommandChannel(rt.robot_id, create=True, prefix=f"{prefix}_cmd")
    rt.backend.gripper_deg = open_deg
    rt.backend.mock_grasp_contact_deg = 0.0
    rt.enable_motors()
    return rt


def _step_stream(rt, *, holder: str, target_deg: float, ticks: int = 80, torque_nm: float | None = None):
    from rebot_contracts import ControlMode, RTCommandPacket

    lease = rt.acquire_lease(holder=holder, mode=ControlMode.TRAJ_TRACK)
    q_hold = list(rt.backend.q)
    dt = 0.005
    for i in range(ticks):
        orig_send = rt.backend.send_mit
        if torque_nm is not None:
            rt.backend.gripper_torque_nm = torque_nm

            def _send_with_torq(*args, **kwargs):
                ok = orig_send(*args, **kwargs)
                rt.backend.gripper_torque_nm = torque_nm
                return ok

            rt.backend.send_mit = _send_with_torq
        pkt = RTCommandPacket(
            robot_id=rt.robot_id,
            lease_id=lease.lease_id,
            mode=ControlMode.TRAJ_TRACK,
            q_des_rad=q_hold,
            dq_des_rad_s=[0.0] * 6,
            gripper_deg=target_deg,
            max_speed_rad_s=0.35,
            cbf_enabled=False,
            tactile_guard_enabled=False,
            heartbeat_seq=i + 1,
            monotonic_ns=time.monotonic_ns(),
            armed=True,
        )
        rt.shm_cmd.write(pkt)
        rt._last_cmd_rx_mono = time.monotonic()
        rt._control_step(dt)
        if torque_nm is not None:
            rt.backend.send_mit = orig_send
    return lease


def test_rt_calib_gripper_jog_unlock_ceiling_hold_and_normal_clamp(tmp_path: Path):
    from rebot_contracts import ControlMode

    rt = _make_mock_rt(tmp_path, closed_deg=0.0, open_deg=273.83)
    try:
        # 1. Calibration jog can open wider than saved open_deg (273.83 -> 305.0)
        lease = _step_stream(rt, holder="calib_gripper_jog", target_deg=305.0, ticks=90)
        assert rt._gripper_cmd_deg > 300.0
        assert rt.backend.gripper_deg > 300.0

        # 2. Releasing calib_gripper_jog into HOLD_GRAVITY keeps jogged angle (no snap back to 273.83)
        rt.release_lease(lease.lease_id)
        held_deg = float(rt._gripper_cmd_deg)
        assert held_deg > 300.0
        for _ in range(20):
            rt._control_step(0.005)
        assert rt._mode == ControlMode.HOLD_GRAVITY
        assert rt._gripper_cmd_deg > 300.0

        # 3. Hard ceiling stays 320.0 deg during calibration jog
        lease2 = _step_stream(rt, holder="calib_gripper_jog", target_deg=350.0, ticks=80)
        assert rt._gripper_cmd_deg <= 320.0 + 1e-6
        assert rt._gripper_cmd_deg >= 315.0
        rt.release_lease(lease2.lease_id)

        # 4. Normal teleop_gripper stays strictly clamped to saved open_deg (273.83)
        rt.backend.gripper_deg = 260.0
        rt._gripper_cmd_deg = 260.0
        lease3 = _step_stream(rt, holder="teleop_gripper", target_deg=305.0, ticks=60)
        assert rt._gripper_cmd_deg <= 273.83 + 1e-4
        rt.release_lease(lease3.lease_id)

        # 5. Open-stop torque guard stops advancing past measured gripper_deg
        rt.backend.gripper_deg = 282.0
        rt._gripper_cmd_deg = 282.0
        lease4 = _step_stream(rt, holder="calib_gripper_jog", target_deg=315.0, ticks=10, torque_nm=2.1)
        assert rt._gripper_cmd_deg <= rt.backend.gripper_deg + 0.5
        rt.release_lease(lease4.lease_id)
    finally:
        if rt.shm_cmd is not None:
            rt.shm_cmd.close()
            if hasattr(rt.shm_cmd, "unlink"):
                try:
                    rt.shm_cmd.unlink()
                except Exception:
                    pass
        rt.backend.close()


def test_gateway_jog_gripper_real_does_not_clamp_to_old_open_deg():
    from rebot_contracts import ControlMode
    from rebot_gateway.app import ReBotGatewayContext

    captured: list[dict] = []
    ee = SimpleNamespace(closed_deg=0.0, open_deg=273.83)
    robot = SimpleNamespace(
        end_effector=ee,
        calibration_status=SimpleNamespace(gripper_stale=False),
    )
    js_now = SimpleNamespace(
        q_act_rad=[0.0] * 6,
        gripper_deg=273.8,
        gripper_torque_nm=0.1,
        gripper_vel_rad_s=0.0,
        motors_enabled=True,
        monotonic_ns=time.monotonic_ns(),
    )
    js_after = SimpleNamespace(
        q_act_rad=[0.0] * 6,
        gripper_deg=305.0,
        gripper_torque_nm=0.1,
        gripper_vel_rad_s=0.0,
        motors_enabled=True,
        monotonic_ns=time.monotonic_ns(),
    )
    call_idx = {"n": 0}

    def _read_js():
        call_idx["n"] += 1
        return js_now if call_idx["n"] == 1 else js_after

    def _stream(*args, **kwargs):
        captured.append(dict(kwargs))
        return {"ok": True, "arrived": True}

    sf = SimpleNamespace(
        estop_latched=False,
        m6_fault_latched=False,
        motors_enabled=True,
        can_feedback_fresh=True,
        can_error="",
        active_mode=ControlMode.HOLD_GRAVITY,
    )
    fake_ctx = SimpleNamespace(
        profile=SimpleNamespace(
            primary_robot=lambda: robot,
            assembly=SimpleNamespace(end_effector="tactile_gripper_v13"),
        ),
        teach=SimpleNamespace(status_dict=lambda: {"legacy_mode": False, "state": "idle", "active": False}),
        belief=SimpleNamespace(held_object=None, joint_state=js_now, tactile=SimpleNamespace(total_force_adc=0.0)),
        bridge=SimpleNamespace(
            backend_name="real",
            get_safety_status=lambda: sf,
            read_joint_state=_read_js,
            read_tactile=lambda: SimpleNamespace(total_force_adc=0.0),
            get_tactile_guard_status=lambda: {"ok": True, "session_id": None, "v13_held": ""},
            stream_joint_trajectory=_stream,
        ),
    )
    fake_ctx.get_gripper_calib_status = lambda: {
        "ok": True,
        "closed_deg": ee.closed_deg,
        "open_deg": ee.open_deg,
        "draft_closed_deg": None,
        "draft_open_deg": None,
        "current_gripper_deg": js_after.gripper_deg,
        "total_force_adc": 0.0,
        "free_teach_active": False,
        "gripper_stale": False,
        "motors_enabled": True,
        "estop_latched": False,
    }

    res = ReBotGatewayContext.jog_gripper(fake_ctx, target_deg=305.0)
    assert res["ok"] is True
    assert captured and captured[-1]["holder"] == "calib_gripper_jog"
    assert captured[-1]["gripper_deg"] == pytest.approx(305.0)

    # Mechanical open stop hit: high torque and not arrived -> returns ok=True, mechanical_stop=True
    js_stalled = SimpleNamespace(
        q_act_rad=[0.0] * 6,
        gripper_deg=291.2,
        gripper_torque_nm=1.65,
        gripper_vel_rad_s=0.01,
        motors_enabled=True,
        monotonic_ns=time.monotonic_ns(),
    )
    call_idx["n"] = 0
    fake_ctx.bridge.read_joint_state = lambda: js_now if call_idx.__setitem__("n", call_idx["n"] + 1) or call_idx["n"] == 1 else js_stalled
    fake_ctx.bridge.stream_joint_trajectory = lambda *a, **kw: {"ok": True, "arrived": False}
    fake_ctx.get_gripper_calib_status = lambda: {
        "ok": True,
        "closed_deg": ee.closed_deg,
        "open_deg": ee.open_deg,
        "draft_closed_deg": None,
        "draft_open_deg": None,
        "current_gripper_deg": js_stalled.gripper_deg,
        "total_force_adc": 0.0,
        "free_teach_active": False,
        "gripper_stale": False,
        "motors_enabled": True,
        "estop_latched": False,
    }
    res_stop = ReBotGatewayContext.jog_gripper(fake_ctx, target_deg=320.0)
    assert res_stop["ok"] is True
    assert res_stop["mechanical_stop"] is True
    assert "记录张开位" in res_stop["note"]


def test_vision_grasp_config_independent_cup_defaults_and_reset(tmp_path: Path):
    from rebot_core.vision_grasp_config import (
        ORIGINAL_CUP_GRASP_XYZ_OFFSET_M,
        ORIGINAL_CUP_RADIAL_BIAS_M,
        VisionGraspConfigStore,
    )

    # 1. Fresh store gets original 1:1 cup defaults
    store = VisionGraspConfigStore(config_path=tmp_path / "vg_fresh.json")
    s0 = store.snapshot()
    assert s0["cup_grasp_xyz_offset_m"] == ORIGINAL_CUP_GRASP_XYZ_OFFSET_M == [-0.015, 0.0, 0.015]
    assert s0["cup_radial_bias_m"] == ORIGINAL_CUP_RADIAL_BIAS_M == -0.010

    # 2. Updating general grasp_xyz_offset_m never mutates cup params, and vice versa
    store.update({"grasp_xyz_offset_m": [0.02, -0.01, 0.005], "grasp_depth_bias_m": 0.008})
    store.update({"cup_grasp_xyz_offset_m": [-0.025, 0.004, 0.022], "cup_radial_bias_m": -0.018})
    s1 = store.snapshot()
    assert s1["grasp_xyz_offset_m"] == [0.02, -0.01, 0.005]
    assert s1["grasp_depth_bias_m"] == 0.008
    assert s1["cup_grasp_xyz_offset_m"] == [-0.025, 0.004, 0.022]
    assert s1["cup_radial_bias_m"] == -0.018

    # 3. reset_cup_params restores ONLY cup params
    s2 = store.update({"reset_cup_params": True})
    assert s2["cup_grasp_xyz_offset_m"] == [-0.015, 0.0, 0.015]
    assert s2["cup_radial_bias_m"] == -0.010
    assert s2["grasp_xyz_offset_m"] == [0.02, -0.01, 0.005]
    assert s2["grasp_depth_bias_m"] == 0.008

    # 4. reset_advanced restores both general and cup params
    store.update({"cup_grasp_xyz_offset_m": [0.01, 0.02, 0.03], "cup_radial_bias_m": 0.005})
    s3 = store.update({"reset_advanced": True})
    assert s3["grasp_xyz_offset_m"] == [0.0, 0.0, 0.0]
    assert s3["grasp_depth_bias_m"] == 0.0
    assert s3["cup_grasp_xyz_offset_m"] == [-0.015, 0.0, 0.015]
    assert s3["cup_radial_bias_m"] == -0.010

    # 5. Legacy config JSON without cup keys auto-populates original cup defaults
    legacy_path = tmp_path / "vg_legacy.json"
    legacy_path.write_text(json.dumps({"grasp_xyz_offset_m": [0.005, 0.0, 0.002]}), encoding="utf-8")
    legacy_store = VisionGraspConfigStore(config_path=legacy_path)
    sl = legacy_store.snapshot()
    assert sl["grasp_xyz_offset_m"] == [0.005, 0.0, 0.002]
    assert sl["cup_grasp_xyz_offset_m"] == [-0.015, 0.0, 0.015]
    assert sl["cup_radial_bias_m"] == -0.010


def test_sidecup_defaults_and_strict_cup_vs_non_cup_isolation(tmp_path: Path):
    from rebot_contracts import DetectedObject, ExecutionMode
    from rebot_contracts.profile import load_profile
    from rebot_core import BeliefStore, PluginExecutionContext
    from rebot_core.vision_grasp_config import VisionGraspConfigStore
    from rebot_grasp_plugins.deep_grasp_estimators import estimate_sidecup_grasps
    from rebot_grasp_plugins.grasp_planner import V13_PAD_CENTER_X, plan_grasp_candidates

    # Verify V13_PAD_CENTER_X unchanged and estimate_sidecup_grasps defaults aligned 1:1 with original project
    assert abs(V13_PAD_CENTER_X - 0.01156) < 1e-6
    sig = inspect.signature(estimate_sidecup_grasps)
    assert sig.parameters["sensor_pad_offset_m"].default == pytest.approx(0.0171)
    assert sig.parameters["radial_bias_m"].default == pytest.approx(-0.010)

    profile = load_profile(HUB_ROOT / "configs/profiles/b601_rs_workstation.yaml")
    store = VisionGraspConfigStore(config_path=tmp_path / "vg_iso.json")
    belief = BeliefStore()
    cup = DetectedObject(
        obj_id=1,
        label="cup",
        confidence=0.92,
        position_base_m=(0.35, 0.0, 0.07),
        size_3d_m=(0.07, 0.07, 0.10),
        bbox_xyxy=(100.0, 100.0, 180.0, 220.0),
    )
    box = DetectedObject(
        obj_id=2,
        label="box",
        confidence=0.92,
        position_base_m=(0.35, 0.05, 0.04),
        size_3d_m=(0.06, 0.06, 0.05),
        bbox_xyxy=(200.0, 100.0, 260.0, 160.0),
    )
    belief.update_detections([cup, box])

    st = SimpleNamespace(
        q_act_rad=[0.0, 0.5, 0.8, -0.5, 0.0, 0.0],
        gripper_deg=270.0,
    )
    bridge = SimpleNamespace(
        mock_sensors=True,
        backend_name="mock",
        read_camera=lambda _cam_id: None,
        read_joint_state=lambda: st,
    )
    ctx = PluginExecutionContext(
        bridge=bridge,
        belief=belief,
        profile=profile,
        vram=None,
        execution_mode=ExecutionMode.SIM_RUN,
        vision_config_store=store,
    )

    # 1. Cup target with use_sidecup=True: invariant to general grasp_xyz_offset_m & grasp_depth_bias_m
    store.update({
        "grasp_xyz_offset_m": [0.0, 0.0, 0.0],
        "grasp_depth_bias_m": 0.0,
        "cup_grasp_xyz_offset_m": [-0.015, 0.0, 0.015],
        "cup_radial_bias_m": -0.010,
    })
    p_cup_a = plan_grasp_candidates(ctx, {"target": "cup", "algorithm": "obb", "use_sidecup": True})
    assert p_cup_a.ok, p_cup_a.summary
    assert p_cup_a.data["compensation_profile"] == "cup"
    assert p_cup_a.data["applied_xyz_offset_m"] == [-0.015, 0.0, 0.015]
    assert p_cup_a.data["cup_radial_bias_m"] == -0.010
    assert p_cup_a.data["algorithm_used"] == "sidecup"

    # Verify shallower oblique pitch is NOT penalized below steeper pitch
    sc_cands = [c for c in p_cup_a.data["candidates"] if c["planner_layer"] == "sidecup"]
    assert sc_cands[0]["score"] >= sc_cands[-1]["score"]

    # Mutate general params dramatically -> cup grasp pose must remain IDENTICAL
    store.update({"grasp_xyz_offset_m": [0.04, -0.03, 0.02], "grasp_depth_bias_m": 0.018})
    p_cup_b = plan_grasp_candidates(ctx, {"target": "cup", "algorithm": "obb", "use_sidecup": True})
    assert p_cup_b.ok
    assert p_cup_b.data["selected_grasp"]["grasp_pos_m"] == p_cup_a.data["selected_grasp"]["grasp_pos_m"]

    # 2. Cup target with use_sidecup=False: STILL strictly isolated to cup XYZ offset
    p_cup_obb_1 = plan_grasp_candidates(ctx, {"target": "cup", "algorithm": "obb", "use_sidecup": False})
    assert p_cup_obb_1.ok
    assert p_cup_obb_1.data["compensation_profile"] == "cup"
    assert p_cup_obb_1.data["applied_xyz_offset_m"] == [-0.015, 0.0, 0.015]
    store.update({"grasp_xyz_offset_m": [-0.03, 0.02, -0.01], "grasp_depth_bias_m": -0.015})
    p_cup_obb_2 = plan_grasp_candidates(ctx, {"target": "cup", "algorithm": "obb", "use_sidecup": False})
    assert p_cup_obb_2.ok
    assert p_cup_obb_2.data["selected_grasp"]["grasp_pos_m"] == p_cup_obb_1.data["selected_grasp"]["grasp_pos_m"]

    # 3. Non-cup target (box): invariant to cup_grasp_xyz_offset_m & cup_radial_bias_m
    store.update({
        "grasp_xyz_offset_m": [0.01, -0.005, 0.004],
        "grasp_depth_bias_m": 0.0,
        "cup_grasp_xyz_offset_m": [-0.015, 0.0, 0.015],
        "cup_radial_bias_m": -0.010,
    })
    p_box_a = plan_grasp_candidates(ctx, {"target": "box", "algorithm": "obb", "use_sidecup": True})
    assert p_box_a.ok
    assert p_box_a.data["compensation_profile"] == "general"
    assert p_box_a.data["applied_xyz_offset_m"] == [0.01, -0.005, 0.004]
    assert p_box_a.data["cup_radial_bias_m"] is None

    store.update({"cup_grasp_xyz_offset_m": [0.05, 0.04, 0.03], "cup_radial_bias_m": 0.02})
    p_box_b = plan_grasp_candidates(ctx, {"target": "box", "algorithm": "obb", "use_sidecup": True})
    assert p_box_b.ok
    assert p_box_b.data["selected_grasp"]["grasp_pos_m"] == p_box_a.data["selected_grasp"]["grasp_pos_m"]
