"""Regression tests covering 2026-12-22 Hub UX, Skills-Agent bridge, TCP Pivot, Gripper, Tactile & Watcher fixes."""

from __future__ import annotations

import math
import pathlib
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest

from rebot_agent import ReBotAgentOrchestrator
from rebot_contracts import (
    ControlMode,
    DetectedObject,
    ExecutionMode,
    JointState,
    TcpPivotConfig,
    load_profile,
    resolve_asset_path,
)
from rebot_core import (
    BeliefStore,
    HybridTaskGraphEngine,
    PluginRegistry,
    VramSlotManager,
    WorldWatcher,
)
from rebot_rt_daemon.mit_v15_core import PinocchioDynamicsModel
from rebot_rt_daemon.tcp_pivot import TcpPivotController
from rebot_sensor_daemon.tactile.sen0705_rs485 import SEN0705TactileDriver


def _build_mock_orchestrator():
    profile = load_profile("configs/profiles/b601_rs_workstation.yaml").model_copy(deep=True)
    belief = BeliefStore()
    belief.joint_state = JointState(
        q_act_rad=[0.0, 0.5, 0.7, 0.2, 0.0, 0.0],
        dq_act_rad_s=[0.0] * 6,
        tau_act_nm=[0.0] * 6,
        gripper_deg=120.0,
    )
    registry = PluginRegistry()
    registry.discover_builtin_plugins()
    vram = VramSlotManager()

    bridge = MagicMock()
    bridge.backend_name = "mock"
    bridge.mock_sensors = True
    bridge.read_joint_state.return_value = belief.joint_state
    bridge.read_camera.return_value = None
    bridge.get_safety_status.return_value = SimpleNamespace(
        active_mode=ControlMode(0),
        motors_enabled=True,
        estop_latched=False,
        m6_fault_latched=False,
        can_feedback_fresh=True,
        can_error=False,
        bus_released=False,
        gravity_stale=False,
        right_wall_accepted=True,
    )
    bridge.set_gripper_range.return_value = {"ok": True}

    engine = HybridTaskGraphEngine(registry=registry, bridge=bridge, belief=belief, profile=profile, vram=vram)
    orch = ReBotAgentOrchestrator(
        registry=registry,
        engine=engine,
        bridge=bridge,
        belief=belief,
        profile=profile,
        vram=vram,
    )

    handeye_state = {
        "active": False,
        "stage": "idle",
        "mode": "eye_in_hand",
        "cam_id": "wrist_rgbd",
        "workflow_mode": "manual",
        "marker_size_m": 0.05,
        "aruco_dict": "DICT_4X4_50",
        "drag_active": False,
        "auto_running": False,
        "samples": [],
        "sample_count": 0,
        "valid_count": 0,
    }
    draft = {"closed_deg": None, "open_deg": None}

    class _FakeCalibOps:
        def get_gripper_calib_status(self):
            ee = profile.primary_robot().end_effector
            return {
                "current_gripper_deg": 120.0,
                "closed_deg": ee.closed_deg,
                "open_deg": ee.open_deg,
                "draft_closed_deg": draft["closed_deg"],
                "draft_open_deg": draft["open_deg"],
                "total_force_adc": 0.0,
            }

        def mark_gripper_limit(self, which):
            draft[f"{which}_deg"] = 5.0 if which == "closed" else 280.0
            return self.get_gripper_calib_status()

        def save_gripper_range(self, *, closed_deg=None, open_deg=None):
            ee = profile.primary_robot().end_effector
            ee.closed_deg = float(closed_deg if closed_deg is not None else (draft["closed_deg"] or ee.closed_deg))
            ee.open_deg = float(open_deg if open_deg is not None else (draft["open_deg"] or ee.open_deg))
            profile.primary_robot().calibration_status.gripper_stale = False
            draft["closed_deg"] = None
            draft["open_deg"] = None
            return {**self.get_gripper_calib_status(), "ok": True, "profile_persisted": True}

        def update_handeye_session(self, **kwargs):
            handeye_state.update({k: v for k, v in kwargs.items() if v is not None})
            return dict(handeye_state)

        def get_handeye_session(self):
            return dict(handeye_state)

    orch._ops["calib_ops"] = _FakeCalibOps()
    return orch, profile, handeye_state


def test_gripper_wizard_bypasses_live_llm_and_clears_stale():
    orch, profile, _ = _build_mock_orchestrator()
    profile.primary_robot().calibration_status.gripper_stale = True

    # Simulate online Ollama Qwen3 14B — wizard MUST still intercept deterministically!
    orch.llm_router.has_live_llm = lambda: True
    orch.react_engine.run = MagicMock(side_effect=AssertionError("Should NOT invoke ReAct LLM for gripper wizard!"))

    resp = orch.handle_chat("我要设置夹爪开合", execution_mode=ExecutionMode.REAL_AUTO)
    assert resp.reflex_action == "calib_gripper_wizard"
    assert resp.approval_card is not None
    assert resp.approval_card.card_type == "CalibrationWizardCard"
    assert "gripper_mark_closed" in resp.approval_card.actions
    assert "gripper_mark_open" in resp.approval_card.actions
    assert "gripper_save_range" in resp.approval_card.actions
    orch.react_engine.run.assert_not_called()

    save_resp = orch.handle_chat("保存夹爪开合", execution_mode=ExecutionMode.REAL_AUTO)
    assert save_resp.reflex_action == "calib_gripper_saved"
    assert profile.primary_robot().calibration_status.gripper_stale is False


def test_all_25_skills_route_through_agent_and_handeye_opens_live_monitor():
    orch, _, handeye_state = _build_mock_orchestrator()
    orch.llm_router.has_live_llm = lambda: True
    orch.react_engine.run = MagicMock(side_effect=AssertionError("Skills bridge must be deterministic!"))

    skills_dir = pathlib.Path("skills")
    skill_names = sorted(d.name for d in skills_dir.iterdir() if d.is_dir() and (d / "workflow.yaml").exists())
    assert len(skill_names) >= 25

    for sname in skill_names:
        resp = orch.handle_chat(f"[skill:{sname}]", execution_mode=ExecutionMode.REAL_DRY_RUN)
        assert resp.matched_skill == sname, f"{sname} mismatch: {resp.matched_skill}"
        if sname == "teach_path_replay":
            # Empty teach library (or absent teach_ops) returns clear guidance or workflow approval card instead of crashing
            assert resp.reflex_action in ("skill_teach_replay_empty", "skill_teach_replay_ready", "skill_approval_card")
        elif sname == "auto_handeye_calibration":
            assert resp.approval_card is not None
            assert handeye_state["active"] is True
            assert handeye_state["workflow_mode"] == "auto"
        else:
            assert resp.approval_card is not None or resp.proposed_graph is not None, (
                f"Skill {sname} did not produce interactive card (action={resp.reflex_action})"
            )

    # Natural-language "自动手眼标定" with live LLM online must route to Habit workflow AND open live camera
    handeye_state["active"] = False
    r_auto_he = orch.handle_chat("自动手眼标定", execution_mode=ExecutionMode.REAL_DRY_RUN)
    assert r_auto_he.matched_skill == "auto_handeye_calibration"
    assert r_auto_he.proposed_graph is not None
    assert any(n.plugin == "calibration.auto_handeye" for n in r_auto_he.proposed_graph.nodes)
    assert handeye_state["active"] is True


def test_tcp_pivot_no_j3_breach_no_stall_and_smooth_velocity():
    prof = load_profile("configs/profiles/b601_rs_workstation.yaml")
    r = prof.primary_robot()
    dyn = PinocchioDynamicsModel(
        resolve_asset_path(r.assets.urdf),
        tcp_frame=r.assets.tcp_frame or "gripper_end",
        joint_offset_rad=list(r.joint_offset_rad),
    )
    ctrl = TcpPivotController(dyn, closed_deg=0.22, open_deg=287.65)
    ctrl.configure(TcpPivotConfig.from_preset("standard", record_csv_trace=False))

    # Start right near the real 2026-12-22 18:34 anchor pose that triggered J3 hard-stop slam
    q_start = np.array([-0.35, 0.55, 0.62, 0.25, -0.15, 0.0], dtype=np.float64)
    ctrl.set_anchor(q_start, fb_gripper_deg=0.22, start_motion=True, reset_trace=True)

    q_act = q_start.copy()
    dq_act = np.zeros(6, dtype=np.float64)
    tau_act = np.zeros(6, dtype=np.float64)
    kp_base = np.array([80.0, 120.0, 120.0, 40.0, 40.0, 40.0])
    kd_base = np.array([4.0, 6.0, 6.0, 2.0, 2.0, 2.0])

    min_j3 = 999.0
    zero_vscale_streak = 0
    max_zero_vscale_streak = 0
    sat_count = 0
    total_ticks = 0
    max_cmd_err_mm = 0.0

    # Roll through all 5 medley stages (~55s worth at 200Hz = 11000 ticks, step every 0.005s)
    dt = 0.005
    for i in range(11000):
        res = ctrl.compute_step(
            q_act,
            dq_act,
            tau_act,
            0.22,
            kp_base=kp_base,
            kd_base=kd_base,
            dt_s=dt,
            now_mono=i * dt,
        )
        # First-order physical joint tracking model
        q_act = q_act + 0.35 * (res.q_send - q_act)
        dq_act = res.dq_send
        min_j3 = min(min_j3, float(res.q_cmd_kin[2]))
        max_cmd_err_mm = max(max_cmd_err_mm, float(res.telemetry.cmd_pos_err_norm_m * 1000.0))
        if res.telemetry.saturated:
            sat_count += 1
        if res.telemetry.vel_scale <= 0.001:
            zero_vscale_streak += 1
            max_zero_vscale_streak = max(max_zero_vscale_streak, zero_vscale_streak)
        else:
            zero_vscale_streak = 0
        total_ticks += 1

    # J3 MUST NEVER drop below URDF lower limit (0.0 rad) — previously ratcheted down to -0.019 rad!
    assert min_j3 >= float(dyn.q_min[2]) + 0.03, f"J3 breached safe lower bound: min_j3={min_j3:.4f}"
    # No multi-second vel_scale=0 deadlock (previously 500 ticks / 2.5s!)
    assert max_zero_vscale_streak < 40, f"TCP Pivot stalled for {max_zero_vscale_streak} ticks"
    assert max_cmd_err_mm < 2.0, f"Command TCP error too high: {max_cmd_err_mm:.2f} mm"
    # Saturation ratio should be way below the old 96%
    sat_ratio = sat_count / total_ticks
    assert sat_ratio < 0.70, f"Expected reduced saturation ratio, got {sat_ratio:.1%}"


def test_sen0705_error_detail_never_nests_recursively():
    drv = SEN0705TactileDriver(left_port="/dev/tactile_left", right_port="/dev/tactile_right")
    drv._dual_port_mode = True
    drv.require_v13 = True

    def _fake_read_pair():
        drv._last_io_error = "slave=1:serial_error(Write timeout)"
        return np.zeros((4, 8), dtype=np.float32), None

    drv._read_pair_raw = _fake_read_pair  # type: ignore[method-assign]
    for _ in range(10):
        drv.read_raw_arrays()

    assert drv.last_error_detail == "right_missing(slave=1:serial_error(Write timeout))"
    assert drv.last_error_detail.count("right_missing") == 1


def test_world_watcher_skips_planning_for_far_background_target():
    profile = load_profile("configs/profiles/b601_rs_workstation.yaml").model_copy(deep=True)
    belief = BeliefStore()
    far_cup = DetectedObject(
        obj_id=1,
        label="cup",
        confidence=0.9,
        position_base_m=(1.33, 0.11, 0.03),
        size_3d_m=(0.08, 0.08, 0.10),
    )

    registry = MagicMock()
    calls = []

    def _exec(plugin_id, ctx, params):
        calls.append(plugin_id)
        if plugin_id == "perception.detect_scene":
            belief.update_detections([far_cup])
            return SimpleNamespace(ok=True, data={"detector_backend": "yoloe"}, summary="ok", error="")
        return SimpleNamespace(ok=True, data={}, summary="ok", error="")

    registry.execute_plugin.side_effect = _exec
    bridge = MagicMock()
    bridge.mock_sensors = False
    bridge.read_camera.return_value = SimpleNamespace(rgb=np.zeros((10, 10, 3), dtype=np.uint8))
    bridge.read_joint_state.return_value = JointState(q_act_rad=[0.0] * 6)

    cfg_store = MagicMock()
    cfg_store.snapshot.return_value = {
        "conf_threshold": 0.25,
        "iou_threshold": 0.45,
        "classes": ["cup"],
        "selected_target": "cup",
        "grasp_algorithm": "obb",
        "use_sidecup": True,
        "action_mode": "pick_only",
    }

    watcher = WorldWatcher(
        registry=registry,
        bridge=bridge,
        belief=belief,
        profile=profile,
        vram=VramSlotManager(),
        vision_config_store=cfg_store,
    )
    watcher.scan_once(force=True, run_selected_planner=False)

    assert "grasp.plan_candidates" not in calls
    assert "超出机械臂工作半径" in watcher.last_planner_diagnostic
