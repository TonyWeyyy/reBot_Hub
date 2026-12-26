"""Parity tests verifying full visual grasp pipeline fixes against rebot_grasp baseline."""

from __future__ import annotations

import math
import time
import uuid
from pathlib import Path
from typing import Any

import numpy as np
from fastapi.testclient import TestClient

from rebot_contracts import (
    CameraFrameMeta,
    ControlMode,
    DetectedObject,
    ExecutionMode,
    GraspCandidate,
    SafetyShieldConfig,
    TactileFrame,
    get_hub_root,
    load_profile,
    resolve_asset_path,
)
from rebot_core import (
    BeliefStore,
    HubRuntimeBridge,
    PluginExecutionContext,
    PluginResult,
    VisionGraspConfigStore,
    VramSlotManager,
    WorldWatcher,
)
from rebot_gateway import ReBotGatewayContext, create_gateway_app
from rebot_grasp_plugins.deep_grasp_estimators import (
    _refine_grasp_line_from_mask,
    estimate_obb_grasps,
    estimate_sidecup_grasps,
)
from rebot_grasp_plugins.grasp_planner import plan_grasp_candidates
from rebot_grasp_plugins.ik_solver import ChainedPinocchioIK, rot_error_vec
from rebot_grasp_plugins.tactile_pick_place import execute_tactile_pick
from rebot_perception_plugins.detector_3d import detect_scene_objects
from rebot_rt_daemon import ControlCommand, PinocchioDynamicsModel, SafetyShield
from rebot_rt_daemon.gripper_force import RSGripperForceController


def _profile_path() -> Path:
    return get_hub_root() / "configs" / "profiles" / "b601_rs_gemini305_soft_tactile.yaml"


def _make_runtime(
    tmp_path: Path,
    tag_prefix: str,
    *,
    vision_config_store: VisionGraspConfigStore | None = None,
) -> tuple[HubRuntimeBridge, PluginExecutionContext]:
    prof = load_profile(_profile_path())
    prof.primary_robot().calibration_status.handeye_stale = False
    tag = f"{tag_prefix}_{uuid.uuid4().hex[:6]}"
    belief = BeliefStore()
    vram = VramSlotManager(probe_gpu=False)
    bridge = HubRuntimeBridge(
        prof,
        belief,
        backend="mock",
        mock_sensors=True,
        embedded=True,
        enable_evdev=False,
        shm_prefix=tag,
        socket_path=tmp_path / f"rt_{tag}.sock",
    )
    bridge.start()
    time.sleep(0.15)
    ctx = PluginExecutionContext(
        bridge=bridge,
        belief=belief,
        profile=prof,
        vram=vram,
        execution_mode=ExecutionMode.SIM_RUN,
        vision_config_store=vision_config_store,
    )
    return bridge, ctx


def _make_gateway_ctx(tmp_path: Path, monkeypatch: Any, tag_prefix: str) -> ReBotGatewayContext:
    cfg_file = tmp_path / f"{tag_prefix}_vg.json"
    monkeypatch.setattr("rebot_core.vision_grasp_config.default_vision_grasp_config_path", lambda: cfg_file)
    tag = f"{tag_prefix}_{uuid.uuid4().hex[:6]}"
    ctx = ReBotGatewayContext(
        _profile_path(),
        backend="mock",
        mock_sensors=True,
        embedded=True,
        enable_evdev=False,
        recordings_dir=tmp_path / "mcap",
        shm_prefix=tag,
        socket_path=tmp_path / f"{tag}.sock",
    )
    ctx.vision_grasp_config = VisionGraspConfigStore(cfg_file)
    ctx.llm_router.keys_file = tmp_path / "llm_keys.json"
    return ctx


def test_safety_shield_workspace_relaxed_and_user_obs_pose_allowed() -> None:
    prof = load_profile(_profile_path())
    ss_cfg = prof.primary_robot().safety_shield
    assert ss_cfg.workspace_max_radius_m == 0.58
    assert list(ss_cfg.workspace_max_m) == [0.60, 0.42, 0.65]
    assert ss_cfg.table_clearance_m == 0.015

    q_min = np.array([-2.8, 0.0, 0.0, -1.57, -1.57, -3.14])
    q_max = np.array([2.8, 3.14, 3.14, 1.57, 1.57, 3.14])
    shield = SafetyShield(ss_cfg, q_min, q_max)
    J = np.eye(6)

    # Normal tabletop reach r=0.45 m must NOT activate soft wall or return-home
    cmd_45 = ControlCommand(
        v_tcp_world=np.array([0.2, 0.0, 0.0]),
        w_tcp_world=np.zeros(3),
        dq_des=np.array([0.2, 0.0, 0.0, 0.0, 0.0, 0.0]),
        tcp_pos_cmd=np.array([0.45, 0.0, 0.25]),
        jacobian_cmd=J,
    )
    res_45 = shield.filter(cmd_45, np.array([0.0, 1.0, 1.0, -1.0, 0.0, 0.0]), 0.01)
    assert res_45.soft_wall_active is False
    assert res_45.trigger_return_home is False

    # Gentle jitter right inside 0.576 m must NOT prematurely trip wall_leak_stop
    cmd_576 = ControlCommand(
        v_tcp_world=np.array([0.002, 0.0, 0.0]),
        w_tcp_world=np.zeros(3),
        dq_des=np.array([0.002, 0.0, 0.0, 0.0, 0.0, 0.0]),
        tcp_pos_cmd=np.array([0.576, 0.0, 0.25]),
        jacobian_cmd=J,
    )
    res_576 = shield.filter(cmd_576, np.array([0.0, 1.0, 1.0, -1.0, 0.0, 0.0]), 0.01)
    assert res_576.trigger_return_home is False
    assert res_576.soft_wall_active is False

    # Beyond hard breach (> 0.58 + 0.05) triggers safe return home
    cmd_breach = ControlCommand(
        v_tcp_world=np.zeros(3),
        w_tcp_world=np.zeros(3),
        dq_des=np.zeros(6),
        tcp_pos_cmd=np.array([0.65, 0.0, 0.25]),
        jacobian_cmd=J,
    )
    res_breach = shield.filter(cmd_breach, np.array([0.0, 1.0, 1.0, -1.0, 0.0, 0.0]), 0.01)
    assert res_breach.trigger_return_home is True

    # Real user recorded observation pose from failed log computes valid FK within bounds
    dyn = PinocchioDynamicsModel(resolve_asset_path(prof.primary_robot().assets.urdf))
    q_obs = np.array([0.01266, 0.94228, 1.33269, -1.2184, -0.04679, 0.00882])
    pos_obs, _, _ = dyn.fk_and_jacobian(q_obs)
    assert math.hypot(float(pos_obs[0]), float(pos_obs[1])) < ss_cfg.workspace_max_radius_m


def test_stream_joint_trajectory_arrival_verification_fails_when_stalled(tmp_path: Path, monkeypatch: Any) -> None:
    bridge, _ctx = _make_runtime(tmp_path, "arr_fail")
    try:
        # Keep valid heartbeats while holding the initial position. Dropping
        # the whole packet exercises the watchdog instead of arrival timeout.
        q0 = list(bridge.read_joint_state().q_act_rad)
        send = bridge.send_rt_command
        def stall(packet):
            return send(packet.model_copy(update={"q_des_rad": q0, "dq_des_rad_s": [0.]*6}))
        monkeypatch.setattr(bridge, "send_rt_command", stall)
        q_far = [q0[0] + 0.35] + list(q0[1:])
        res = bridge.stream_joint_trajectory(
            [q0, q_far],
            max_speed_rad_s=1.0,
            dt_s=0.02,
            wait_in_mock=True,
            require_arrival=True,
            arrival_tol_rad=0.05,
        )
        assert res["ok"] is False
        assert res["arrived"] is False
        assert str(res["error"]).startswith("trajectory_not_arrived")
        assert float(res["final_joint_err_rad"]) > 0.20
    finally:
        bridge.stop()


def test_rs_gripper_force_controller_and_rt_daemon_close_hold_slip_and_empty(tmp_path: Path) -> None:
    # 1. Pure state machine: torque contact -> tightening -> holding -> slip
    ctrl = RSGripperForceController(startup_dist_rad=0.15)
    t = 10.0
    ctrl.start_close(math.radians(280.0), now_mono=t, force_tier="L4_standard", timeout_s=3.0)
    cmd_free = ctrl.tick(math.radians(275.0), -2.5, -0.05, t + 0.02)
    assert cmd_free is not None and cmd_free[2] == 0.0  # kp == 0 velocity-damped close
    assert ctrl.state == ctrl.STATE_CLOSING

    # Hit object at 120 deg with contact torque
    cmd_hit = ctrl.tick(math.radians(120.0), -0.05, 0.85, t + 0.20)
    assert cmd_hit is not None
    assert ctrl.state in (ctrl.STATE_TIGHTENING, ctrl.STATE_HOLDING)
    cmd_hold = ctrl.tick(math.radians(108.5), 0.0, 0.70, t + 0.55)
    assert cmd_hold is not None
    assert ctrl.state == ctrl.STATE_HOLDING
    assert ctrl.grasped is True
    assert ctrl.is_holding(math.radians(108.5)) is True

    # Slip to closed hard stop detected immediately
    ctrl.tick(math.radians(0.5), 0.0, 0.1, t + 0.70)
    assert ctrl.slipped is True
    assert ctrl.is_holding(math.radians(0.5)) is False

    # 2. Pure state machine: empty grasp goes straight to closed hard stop
    ctrl.release()
    ctrl.start_close(math.radians(280.0), now_mono=20.0, force_tier="L4_standard")
    out_empty = ctrl.tick(math.radians(1.0), 0.0, 0.0, 20.4)
    assert out_empty is None
    assert ctrl.done is True
    assert ctrl.grasped is False
    assert ctrl.reason == "empty_grasp_hard_stop"

    # 3. Live RT Daemon + MockArmBackend closed-loop force grasp & empty grasp
    bridge, _ctx = _make_runtime(tmp_path, "grp_force")
    try:
        q_cur = list(bridge.read_joint_state().q_act_rad)
        bridge.stream_joint_trajectory([q_cur], gripper_deg=285.0, wait_for_arrival=False)
        time.sleep(0.12)
        res_start = bridge.gripper_force_close(force_tier="L4_standard", timeout_s=3.0)
        assert res_start["ok"] is True
        res_ok: dict[str, Any] = res_start
        dl = time.monotonic() + 3.0
        while time.monotonic() < dl:
            res_ok = bridge.gripper_force_status()
            if res_ok.get("done"):
                break
            time.sleep(0.02)
        assert res_ok["done"] is True
        assert res_ok["grasped"] is True
        assert res_ok["is_holding"] is True

        st_rel = bridge.gripper_force_release()
        assert st_rel["ok"] is True
        assert bridge.gripper_force_status()["active"] is False

        # Empty grasp simulation (jaws close all the way to 0.0 deg)
        bridge.rt_daemon.backend.mock_grasp_contact_deg = 0.0
        q_cur = list(bridge.read_joint_state().q_act_rad)
        bridge.stream_joint_trajectory([q_cur], gripper_deg=285.0, wait_for_arrival=False)
        time.sleep(0.12)
        bridge.gripper_force_close(force_tier="L4_standard", timeout_s=3.0)
        res_empty: dict[str, Any] = {}
        dl2 = time.monotonic() + 3.0
        while time.monotonic() < dl2:
            res_empty = bridge.gripper_force_status()
            if res_empty.get("done"):
                break
            time.sleep(0.02)
        assert res_empty["done"] is True
        assert res_empty["grasped"] is False
        assert res_empty["is_holding"] is False
        assert res_empty["reason"] == "empty_grasp_hard_stop"
    finally:
        bridge.stop()


def test_chained_pinocchio_ik_strict_convergence_and_orientation_rejection() -> None:
    prof = load_profile(_profile_path())
    ik = ChainedPinocchioIK(prof)
    q_ref = np.array([0.08, 0.88, 0.96, -0.92, 0.05, -0.04], dtype=np.float64)
    pos_ref, R_ref, _ = ik.dyn.fk_and_jacobian(q_ref)
    from scipy.spatial.transform import Rotation as SciRot  # noqa: PLC0415

    q_xyzw = SciRot.from_matrix(R_ref).as_quat()
    quat_ref = [float(q_xyzw[3]), float(q_xyzw[0]), float(q_xyzw[1]), float(q_xyzw[2])]

    q_seed = q_ref + np.array([0.12, -0.15, 0.14, -0.12, 0.15, -0.15])
    ok, q_sol, pos_err = ik.solve(pos_ref, quat_ref, q_seed=q_seed, pos_tol_m=0.005, rot_tol_rad=0.08)
    assert ok is True
    assert pos_err < 0.003
    _, R_sol, _ = ik.dyn.fk_and_jacobian(q_sol)
    rot_err = float(np.linalg.norm(rot_error_vec(R_ref, R_sol)))
    assert rot_err < 0.052  # < 3 deg

    # Unachievable orientation at workspace edge should not claim strict convergence
    ok_bad, _q_bad, _err_bad = ik.solve(
        [0.48, 0.0, 0.03],
        [0.0, 1.0, 0.0, 0.0],
        pos_tol_m=0.004,
        rot_tol_rad=0.04,
        allow_fallback_seed=False,
        max_iters=60,
    )
    assert ok_bad is False


def test_depth_fusion_obb_refinement_and_sidecup_pointcloud(tmp_path: Path, monkeypatch: Any) -> None:
    bridge, _ctx = _make_runtime(tmp_path, "depth_fus")
    try:
        # 3-frame median depth fusion rejects zero holes & single-frame noise
        monkeypatch.setattr(bridge, "mock_sensors", False)
        meta1 = CameraFrameMeta(cam_id="wrist_rgbd", seq=1, width=4, height=4, fx=500.0, fy=500.0, cx=2.0, cy=2.0)
        meta2 = CameraFrameMeta(cam_id="wrist_rgbd", seq=2, width=4, height=4, fx=500.0, fy=500.0, cx=2.0, cy=2.0)
        meta3 = CameraFrameMeta(cam_id="wrist_rgbd", seq=3, width=4, height=4, fx=500.0, fy=500.0, cx=2.0, cy=2.0)
        d1 = np.full((4, 4), 0.40, dtype=np.float32)
        d2 = np.full((4, 4), 0.41, dtype=np.float32)
        d3 = np.full((4, 4), 0.90, dtype=np.float32)  # outlier
        d1[1, 1] = 0.0  # hole -> ignored in non-zero median, leaving median(0.41, 0.90) = 0.655
        d2[2, 2] = 0.405
        frames = iter(
            [
                (np.zeros((4, 4, 3), dtype=np.uint8), d1, meta1),
                (np.zeros((4, 4, 3), dtype=np.uint8), d2, meta2),
                (np.zeros((4, 4, 3), dtype=np.uint8), d3, meta3),
            ]
        )
        monkeypatch.setattr(bridge, "read_camera", lambda cam_id, max_age_s=None: next(frames))
        fused = bridge.read_camera_fused("wrist_rgbd", frames=3, timeout_s=0.1)
        assert fused is not None
        _, depth_med, _ = fused
        assert abs(float(depth_med[0, 0]) - 0.41) < 1e-4
        assert abs(float(depth_med[1, 1]) - 0.655) < 1e-3

        # Mask central cross-section refinement narrows to L-shaped object stem center
        mask = np.zeros((100, 100), dtype=np.uint8)
        mask[20:80, 44:56] = 255
        refined = _refine_grasp_line_from_mask(mask, np.array([50.0, 50.0]), np.array([1.0, 0.0]), 60.0)
        assert refined is not None
        ctr, span = refined
        assert abs(float(ctr[0]) - 49.5) <= 2.0
        assert 9.0 <= span <= 15.0

        # Real-HW safety: allow_synthetic_fallback=False returns [] without depth
        obj = DetectedObject(
            obj_id=2,
            label="toy",
            confidence=0.92,
            position_base_m=(0.42, 0.0, 0.04),
            bbox_xyxy=(280.0, 200.0, 360.0, 280.0),
        )
        assert estimate_obb_grasps(obj, depth_m=None, meta=None, allow_synthetic_fallback=False) == []
        assert len(estimate_obb_grasps(obj, depth_m=None, meta=None, allow_synthetic_fallback=True)) >= 1

        # Point-cloud SideCup generates padded radial grasp from synthetic vertical cup cloud
        # Build a realistic angled eye-in-hand view where cup rows span z_base ~0.01..0.12 m
        w, h = 160, 120
        pitch_cam = math.radians(38.0)
        R_cam2base = np.array(
            [
                [0.0, -math.cos(pitch_cam), math.sin(pitch_cam)],
                [-1.0, 0.0, 0.0],
                [0.0, -math.sin(pitch_cam), -math.cos(pitch_cam)],
            ],
            dtype=np.float64,
        )
        T_cam = np.eye(4, dtype=np.float64)
        T_cam[:3, :3] = R_cam2base
        T_cam[:3, 3] = [0.16, 0.0, 0.35]
        cam_meta = CameraFrameMeta(
            cam_id="wrist_rgbd",
            width=w,
            height=h,
            fx=200.0,
            fy=200.0,
            cx=80.0,
            cy=60.0,
            t_cam2base_flat16=[float(v) for v in T_cam.reshape(-1)],
        )
        depth_cup = np.zeros((h, w), dtype=np.float32)
        seg_cup = np.zeros((h, w), dtype=np.uint8)
        # Cup upright surface at x_base=0.38..0.41, y_base=-0.03..0.03, z_base=0.01..0.13
        R_base2cam = R_cam2base.T
        p_cam_origin = -R_base2cam @ T_cam[:3, 3]
        for z_val in np.linspace(0.015, 0.135, 35):
            for y_val in np.linspace(-0.025, 0.025, 20):
                p_b = np.array([0.38, float(y_val), float(z_val)], dtype=np.float64)
                p_c = R_base2cam @ p_b + p_cam_origin
                if p_c[2] > 0.08:
                    u = int(round(200.0 * p_c[0] / p_c[2] + 80.0))
                    v = int(round(200.0 * p_c[1] / p_c[2] + 60.0))
                    if 0 <= u < w and 0 <= v < h:
                        depth_cup[max(0, v - 1) : min(h, v + 2), max(0, u - 1) : min(w, u + 2)] = float(p_c[2])
                        seg_cup[max(0, v - 1) : min(h, v + 2), max(0, u - 1) : min(w, u + 2)] = 255
        ys_nz, xs_nz = np.nonzero(seg_cup > 0)
        cup_obj = DetectedObject(
            obj_id=3,
            label="cup",
            confidence=0.90,
            position_base_m=(0.40, 0.0, 0.07),
            bbox_xyxy=(float(xs_nz.min()), float(ys_nz.min()), float(xs_nz.max()), float(ys_nz.max())),
        )
        sc_cands = estimate_sidecup_grasps(cup_obj, depth_m=depth_cup, seg_mask=seg_cup, meta=cam_meta)
        assert len(sc_cands) >= 1
        assert all(c.planner_layer == "sidecup" for c in sc_cands)
        assert all(c.grasp_pos_m[0] < 0.41 for c in sc_cands)
    finally:
        bridge.stop()


def test_staged_pick_empty_grasp_aborts_and_returns_to_observe(tmp_path: Path, monkeypatch: Any) -> None:
    cfg_store = VisionGraspConfigStore(tmp_path / "vg_staged.json")
    obs_q = [0.05, 0.72, 0.90, -0.92, -0.04, 0.01]
    cfg_store.set_observation_pose(obs_q)
    bridge, ctx = _make_runtime(tmp_path, "staged_pick", vision_config_store=cfg_store)
    try:
        orig_stream = bridge.stream_joint_trajectory

        def _stream_with_settle(*args: Any, **kwargs: Any) -> dict[str, Any]:
            kwargs.setdefault("wait_in_mock", True)
            kwargs["max_speed_rad_s"] = 1.0
            return orig_stream(*args, **kwargs)

        monkeypatch.setattr(bridge, "stream_joint_trajectory", _stream_with_settle)
        detect_scene_objects(ctx, {"query": "blue_cup", "conf_threshold": 0.2})
        plan = plan_grasp_candidates(ctx, {"target": "blue_cup", "algorithm": "obb", "use_sidecup": True})
        assert plan.ok and ctx.belief.selected_grasp is not None

        # 1. Empty grasp closes to hard stop -> must fail explicitly, leave belief clean, return to obs pose
        monkeypatch.setattr(bridge, "read_tactile", lambda: TactileFrame(sensor_ok=False))
        bridge.rt_daemon.backend.mock_grasp_contact_deg = 0.0
        res_empty = execute_tactile_pick(
            ctx,
            {"target": "blue_cup", "algorithm": "obb", "use_sidecup": True, "cbf_enabled": False, "return_to_observe": True},
        )
        assert res_empty.ok is False
        assert res_empty.error == "empty_grasp"
        assert res_empty.data["returned_to_observe"] is True
        assert ctx.belief.held_object is None
        q_after_empty = list(bridge.read_joint_state().q_act_rad)
        assert max(abs(q_after_empty[i] - obs_q[i]) for i in range(6)) < 0.06

        # 2. Normal object contact succeeds & returns to observation pose while still holding
        bridge.rt_daemon.backend.mock_grasp_contact_deg = None  # default object contact
        res_ok = execute_tactile_pick(
            ctx,
            {"target": "blue_cup", "algorithm": "obb", "use_sidecup": True, "cbf_enabled": False, "return_to_observe": True},
        )
        assert res_ok.ok is True
        assert res_ok.data["close_reason"] in ("holding", "holding:torque_contact", "holding:stall_contact")
        assert float(res_ok.data["final_gripper_deg"]) > 50.0
        assert res_ok.data["returned_to_observe"] is True
        assert ctx.belief.held_object == "blue_cup"
        q_after_ok = list(bridge.read_joint_state().q_act_rad)
        assert max(abs(q_after_ok[i] - obs_q[i]) for i in range(6)) < 0.06
    finally:
        bridge.stop()


def test_world_watcher_suspend_target_lock_and_agent_execute_never_drags(tmp_path: Path, monkeypatch: Any) -> None:
    ctx = _make_gateway_ctx(tmp_path, monkeypatch, "vg_parity")
    ctx.start()
    try:
        # 1. WorldWatcher.suspend() pauses background scan_once(force=False)
        with ctx.world_watcher.suspend("unit_test_hold"):
            st = ctx.world_watcher.scan_once(force=False)
            assert st["paused"] is True
            assert st["paused_reason"] == "suspended:unit_test_hold"
        assert not str(ctx.world_watcher.status_dict()["paused_reason"]).startswith("suspended:")

        # 2. Agent with saved observation pose routes "开始抓取" / "抓取toy" to execute_grasp (never FREE_TEACH),
        #    even when live LLM is enabled!
        obs_q = [0.01266, 0.94228, 1.33269, -1.2184, -0.04679, 0.00882]
        ctx.vision_grasp_config.set_observation_pose(obs_q)
        with ctx._vision_grasp_lock:
            ctx._vision_grasp_state["active"] = True
            ctx._vision_grasp_state["at_observe_pose"] = True
            ctx._vision_grasp_state["pose_drag_active"] = False
        ctx.bridge.stream_joint_trajectory([obs_q], wait_for_arrival=False)

        monkeypatch.setattr(ctx.agent.llm_router, "has_live_llm", lambda: True)
        monkeypatch.setattr(
            ctx.agent.react_engine,
            "run",
            lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("ReAct LLM should not misroute direct execute_grasp")),
        )

        executed_reqs: list[dict[str, Any]] = []
        orig_exec = ctx.vision_grasp_execute

        def spy_exec(req: dict[str, Any] | None = None, *, execution_mode: ExecutionMode | None = None) -> dict[str, Any]:
            executed_reqs.append(dict(req or {}))
            return {
                "ok": True,
                "summary": "抓取成功",
                "vision_grasp_session": ctx.get_vision_grasp_session(),
            }

        monkeypatch.setattr(ctx, "vision_grasp_execute", spy_exec)

        t1 = ctx.agent.handle_chat("开始抓取", execution_mode=ExecutionMode.SIM_RUN)
        assert t1.reflex_action == "vision_grasp_execute"
        assert ctx.bridge.get_safety_status().active_mode != ControlMode.FREE_TEACH

        t2 = ctx.agent.handle_chat("抓取toy", execution_mode=ExecutionMode.SIM_RUN)
        assert t2.reflex_action == "vision_grasp_execute"
        assert executed_reqs[-1].get("target") == "toy"
        assert ctx.bridge.get_safety_status().active_mode != ControlMode.FREE_TEACH

        # 3. #2 target ID re-locking in vision_grasp_execute when detector flips IDs (#2 toy -> #1 toy)
        monkeypatch.setattr(ctx, "vision_grasp_execute", orig_exec)
        ctx.belief.update_detections(
            [
                DetectedObject(obj_id=1, label="box", confidence=0.80, position_base_m=(0.40, 0.22, 0.03)),
                DetectedObject(obj_id=2, label="toy", confidence=0.85, position_base_m=(0.35, -0.02, 0.04)),
            ]
        )
        ctx.vision_grasp_config.update({"selected_target": "#2", "grasp_algorithm": "obb"})
        with ctx._vision_grasp_lock:
            ctx._vision_grasp_state["at_observe_pose"] = False

        captured_pick_targets: list[str] = []

        def fake_exec_plugin(plugin_id: str, _pctx: Any, params: dict[str, Any]) -> Any:
            if plugin_id == "perception.detect_scene":
                # Simulated frame re-orders IDs: toy becomes #1, box becomes #2!
                flipped = [
                    DetectedObject(obj_id=1, label="toy", confidence=0.86, position_base_m=(0.352, -0.018, 0.041)),
                    DetectedObject(obj_id=2, label="box", confidence=0.82, position_base_m=(0.401, 0.221, 0.031)),
                ]
                ctx.belief.update_detections(flipped)
                return PluginResult(ok=True, data={"count": 2}, summary="detected")
            if plugin_id == "perception.update_obstacles":
                return PluginResult(ok=True, data={}, summary="obstacles")
            if plugin_id == "grasp.plan_candidates":
                cand = GraspCandidate(
                    grasp_id="obb_relock",
                    score=0.9,
                    pregrasp_pos_m=(0.352, -0.018, 0.12),
                    grasp_pos_m=(0.352, -0.018, 0.041),
                    retreat_pos_m=(0.352, -0.018, 0.15),
                    quat_wxyz=(0.0, 1.0, 0.0, 0.0),
                    planner_layer="obb",
                )
                ctx.belief.update_grasps([cand], cand)
                captured_pick_targets.append(f"plan:{params.get('target')}")
                return PluginResult(ok=True, data={"target_label": "toy", "algorithm_used": "obb"}, summary="planned")
            if plugin_id == "grasp.execute_pick":
                captured_pick_targets.append(f"pick:{params.get('target')}:cbf={params.get('cbf_enabled')}")
                return PluginResult(ok=True, data={"returned_to_observe": True}, summary="picked")
            return PluginResult(ok=True, data={}, summary="ok")

        monkeypatch.setattr(ctx.registry, "execute_plugin", fake_exec_plugin)
        monkeypatch.setattr(
            ctx,
            "vision_grasp_move_observe_and_detect",
            lambda **_kw: {"ok": True, "vision_grasp_session": ctx.get_vision_grasp_session()},
        )
        res_lock = orig_exec({"move_to_observe_first": True}, execution_mode=ExecutionMode.SIM_RUN)
        assert res_lock["ok"] is True
        assert captured_pick_targets == ["plan:#1", "pick:#1:cbf=True"]

        # 4. API execute route still works
        client = TestClient(create_gateway_app(ctx))
        r_api = client.post("/api/vision_grasp/execute", json={"move_to_observe_first": True, "execution_mode": "SIM_RUN"})
        assert r_api.status_code == 200
        assert r_api.json()["ok"] is True
    finally:
        ctx.stop()


def test_anygrasp_real_runtime_abi_license_and_ik_chain() -> None:
    """Verify bare `.envs/hub` runtime loads MinkowskiEngine + AnyGrasp alongside Pinocchio & executes 3-pt IK."""
    import importlib
    import pytest
    import torch
    from rebot_grasp_plugins.deep_grasp_estimators import (
        AlgorithmUnavailableError,
        _resolve_anygrasp_paths,
        estimate_anygrasp_grasps,
    )

    if not torch.cuda.is_available():
        pytest.skip("CUDA GPU unavailable")
    det_dir, ckpt = _resolve_anygrasp_paths()
    if not (det_dir / "gsnet.so").is_file() or not ckpt.is_file() or not (det_dir / "license").exists():
        pytest.skip("AnyGrasp SDK/checkpoint/license not present")

    # 1. Coexistence check without LD_PRELOAD/LD_LIBRARY_PATH hacks
    for mod_name in ("cv2", "torch", "pinocchio", "open3d", "graspnetAPI", "pointnet2", "knn_pytorch", "MinkowskiEngine"):
        importlib.import_module(mod_name)

    caps = VisionGraspConfigStore.probe_capabilities()
    assert caps["anygrasp"]["available"] is True, caps["anygrasp"]

    # 2. Realistic tabletop + object depth frame at user's observation pose [0.7°, 54.0°, 76.4°, -69.8°, -2.7°, 0.5°]
    prof = load_profile(_profile_path())
    ik = ChainedPinocchioIK(prof)
    q_obs = np.deg2rad([0.7, 54.0, 76.4, -69.8, -2.7, 0.5])

    h, w = 480, 640
    fx, fy, cx, cy = 430.0, 430.0, 320.0, 240.0
    zc = np.array([0.45, 0.0, -0.893], dtype=np.float64)
    zc /= np.linalg.norm(zc)
    xc = np.array([0.0, -1.0, 0.0], dtype=np.float64)
    yc = np.cross(zc, xc)
    yc /= np.linalg.norm(yc)
    T = np.eye(4, dtype=np.float64)
    T[:3, 0] = xc
    T[:3, 1] = yc
    T[:3, 2] = zc
    T[:3, 3] = [0.22, 0.0, 0.42]

    uu, vv = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))
    dx = (uu - cx) / fx
    dy = (vv - cy) / fy
    dz = np.ones_like(dx)
    dirs_base = T[:3, 0] * dx[..., None] + T[:3, 1] * dy[..., None] + T[:3, 2] * dz[..., None]
    t_tbl = (0.0 - T[2, 3]) / np.where(dirs_base[..., 2] < -1e-4, dirs_base[..., 2], -1e-4)
    depth = np.where((t_tbl > 0.1) & (t_tbl < 0.9), t_tbl, 0.0).astype(np.float32)
    t_top = (0.055 - T[2, 3]) / np.where(dirs_base[..., 2] < -1e-4, dirs_base[..., 2], -1e-4)
    pt_top = T[:3, 3] + dirs_base * t_top[..., None]
    in_box = (
        (pt_top[..., 0] >= 0.39)
        & (pt_top[..., 0] <= 0.44)
        & (pt_top[..., 1] >= -0.025)
        & (pt_top[..., 1] <= 0.025)
    )
    depth[in_box] = t_top[in_box].astype(np.float32)
    seg_mask = (in_box.astype(np.uint8) * 255)
    ys, xs = np.nonzero(in_box)
    bbox = (float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max()))
    meta = CameraFrameMeta(
        camera_id="wrist_rgbd",
        frame_seq=1,
        timestamp_ns=1,
        width=w,
        height=h,
        fx=fx,
        fy=fy,
        cx=cx,
        cy=cy,
        depth_scale_m=0.001,
        t_cam2base_flat16=tuple(T.reshape(-1).tolist()),
    )
    obj = DetectedObject(
        obj_id=1,
        label="mouse",
        confidence=0.93,
        position_base_m=(0.415, 0.0, 0.055),
        size_3d_m=(0.05, 0.05, 0.055),
        bbox_xyxy=bbox,
    )

    cands = estimate_anygrasp_grasps(obj, depth_m=depth, seg_mask=seg_mask, meta=meta)
    assert len(cands) >= 1
    assert all(c.planner_layer == "anygrasp" for c in cands)
    assert all(0.005 < c.width_m <= 0.087 and c.score > 0.0 for c in cands)

    ik_ok_cnt = 0
    for c in cands[:10]:
        ok_ch, _knots, _err = ik.check_chain(
            [(c.pregrasp_pos_m, c.quat_wxyz), (c.grasp_pos_m, c.quat_wxyz), (c.retreat_pos_m, c.quat_wxyz)],
            q_seed=q_obs,
            pos_tol_m=0.010,
            rot_tol_rad=0.12,
        )
        if ok_ch:
            ik_ok_cnt += 1
    assert ik_ok_cnt >= 1

    # Confirm explicit diagnostic type exists for unavailable cases
    assert issubclass(AlgorithmUnavailableError, RuntimeError)


def test_anygrasp_license_diagnostic_and_probe_failure(monkeypatch: Any) -> None:
    """Verify probe_capabilities & AnyGrasp loader surface clear diagnostics on Minkowski/license failures."""
    import importlib
    import sys
    import types
    import rebot_grasp_plugins.deep_grasp_estimators as dge

    # 1. probe_capabilities marks available=False cleanly when MinkowskiEngine runtime import fails
    orig_import = importlib.import_module

    def fake_import(name: str, package: str | None = None) -> Any:
        if name == "MinkowskiEngine":
            raise ImportError("mocked CXXABI_1.3.15 mismatch")
        return orig_import(name, package)

    monkeypatch.setattr(importlib, "import_module", fake_import)
    caps_bad_me = VisionGraspConfigStore.probe_capabilities()
    assert caps_bad_me["anygrasp"]["available"] is False
    assert "MinkowskiEngine 加载失败" in caps_bad_me["anygrasp"]["reason"]

    # 2. _ensure_anygrasp_loaded includes Feature ID when check_license returns False
    monkeypatch.setattr(dge, "_ANYGRASP_DET", None)
    fake_gsnet = types.SimpleNamespace(
        check_license=lambda _p: False,
        get_feature_id=lambda: "N48653159963195872945",
        create_detector=lambda _cfg: object(),
    )
    import torch
    monkeypatch.setattr(torch.cuda,"is_available",lambda: True)
    monkeypatch.setitem(sys.modules, "MinkowskiEngine", types.SimpleNamespace())
    monkeypatch.setitem(sys.modules, "gsnet", fake_gsnet)
    try:
        dge._ensure_anygrasp_loaded()
        raise AssertionError("Expected AlgorithmUnavailableError on failed license check")
    except dge.AlgorithmUnavailableError as exc:
        msg = str(exc)
        assert "N48653159963195872945" in msg
        assert "docker0" in msg
    finally:
        dge._ANYGRASP_DET = None


def test_speed_tiers_sanitization_container_exclusion_and_dual_branch_ik(tmp_path: Path, monkeypatch: Any) -> None:
    """Cover 4-tier motion_speed persistence, compound target sanitization, container exclusion & Rx(pi) IK branch."""
    from rebot_agent.orchestrator import ReBotAgentOrchestrator
    from rebot_grasp_plugins.deep_grasp_estimators import symmetric_gripper_quat_wxyz
    from rebot_grasp_plugins.grasp_planner import _select_target_object
    from rebot_grasp_plugins.ik_solver import quat_wxyz_to_rot
    from rebot_grasp_plugins.tactile_pick_place import execute_container_place

    # 1. Config store sanitizes "toy放置到box中", persists motion_speed & observation_pose across restart
    cfg_path = tmp_path / "vg_restart.json"
    s1 = VisionGraspConfigStore(cfg_path)
    obs_q = [0.01266, 0.94228, 1.33269, -1.2184, -0.04679, 0.00882]
    s1.set_observation_pose(obs_q)
    up = s1.update({"selected_target": "toy放置到box中", "motion_speed": "fast"})
    assert up["selected_target"] == "toy"
    assert up["destination"] == "box"
    assert up["action_mode"] == "pick_and_place"
    assert up["motion_speed"] == "fast"
    assert "toy" in up["classes"] and "box" in up["classes"]

    s2 = VisionGraspConfigStore(cfg_path)
    snap2 = s2.snapshot()
    assert snap2["has_observation_pose"] is True
    assert snap2["observation_pose_rad"] == obs_q
    assert snap2["motion_speed"] == "fast"

    # 2. Orchestrator natural language parsing for pick-and-place
    assert ReBotAgentOrchestrator._parse_visual_grasp_execute_intent("抓取toy放置到box中") == ("toy", "box")
    assert ReBotAgentOrchestrator._parse_visual_grasp_execute_intent("把cup放到tray里") == ("cup", "tray")
    assert ReBotAgentOrchestrator._parse_visual_grasp_execute_intent("抓取 #2") == ("#2", "")
    assert ReBotAgentOrchestrator._parse_visual_grasp_execute_intent("开始抓取") == ("", "")

    # 3. Container exclusion + dual-branch symmetric IK + execute_container_place return_to_observe
    bridge, ctx = _make_runtime(tmp_path, "pick_place_cfg", vision_config_store=s2)
    try:
        ctx.belief.update_detections(
            [
                DetectedObject(obj_id=1, label="box", confidence=0.95, position_base_m=(0.45, -0.14, 0.03)),
                DetectedObject(obj_id=2, label="toy", confidence=0.82, position_base_m=(0.35, 0.05, 0.04)),
            ]
        )
        chosen = _select_target_object(ctx, "", "box")
        assert chosen is not None and chosen.label == "toy"

        # Verify symmetric twin quaternion matches R @ Rx(pi)
        q0 = (0.85, 0.12, 0.48, -0.18)
        q1 = symmetric_gripper_quat_wxyz(q0)
        R0 = quat_wxyz_to_rot(q0)
        R1 = quat_wxyz_to_rot(q1)
        assert np.allclose(R1, R0 @ np.diag([1.0, -1.0, -1.0]), atol=1e-4)

        # Speed propagation into teleop_move_ready & execute_container_place
        seen_speeds: list[float] = []
        orig_stream = bridge.stream_joint_trajectory

        def spy_stream(*args: Any, **kwargs: Any) -> dict[str, Any]:
            seen_speeds.append(float(kwargs.get("max_speed_rad_s", 0.0)))
            return orig_stream(*args, **kwargs)

        monkeypatch.setattr(bridge, "stream_joint_trajectory", spy_stream)
        from rebot_teleop_plugins.jog_controller import teleop_move_ready

        mv = teleop_move_ready(ctx, {"use_vision_obs_pose": True, "settle_s": 0.01})
        assert mv.ok
        assert abs(seen_speeds[-1] - 0.65) < 1e-3  # fast move_ready_rad_s=0.65

        res_place = execute_container_place(
            ctx,
            {"destination": "box", "motion_speed": "turbo", "cbf_enabled": False, "return_to_observe": True},
        )
        assert res_place.ok
        assert res_place.data["returned_to_observe"] is True
        assert res_place.data["motion_speed"] == "turbo"
        assert max(seen_speeds[-3:]) > 0.70
    finally:
        bridge.stop()


def test_pointcloud_grasp_renderer_open3d_and_fallback(tmp_path: Path) -> None:
    """Verify real 3D pointcloud + GraspGroup rendering (AnyGrasp/GraspNet/Live-RGBD/Studio fallback)."""
    from graspnetAPI import GraspGroup
    from rebot_gateway.pointcloud_grasp_renderer import PointCloudGraspRenderer

    bridge, ctx = _make_runtime(tmp_path, "pc_vis")
    ren = PointCloudGraspRenderer(width=800, height=450)
    try:
        # 1. Idle / live fallback render (non-blank 800x450 BGR frame)
        img_idle = ren.render(bridge, ctx.belief, yaw_deg=-35.0, pitch_deg=28.0, meta_vg={"grasp_algorithm": "obb"}, force=True)
        assert img_idle.shape == (450, 800, 3)
        assert float(img_idle.std()) > 5.0

        # 2. AnyGrasp real colored point cloud + GraspGroup snapshot
        rng = np.random.default_rng(7)
        pts = np.column_stack(
            [
                rng.uniform(-0.14, 0.14, size=1200),
                rng.uniform(-0.10, 0.10, size=1200),
                rng.uniform(0.32, 0.52, size=1200),
            ]
        ).astype(np.float32)
        cols = rng.uniform(0.2, 0.95, size=(1200, 3)).astype(np.float32)
        gg = GraspGroup(
            np.array(
                [
                    [0.91, 0.055, 0.02, 0.02, 0, 0, 1, 1, 0, 0, 0, 1, 0, 0.01, 0.0, 0.42, -1],
                    [0.72, 0.065, 0.02, 0.02, 0, 0, 1, 0, 1, 0, -1, 0, 0, -0.02, 0.02, 0.43, -1],
                ],
                dtype=np.float64,
            )
        )
        T_c2b = np.array(
            [
                [0.0, 0.0, 1.0, 0.15],
                [-1.0, 0.0, 0.0, 0.0],
                [0.0, -1.0, 0.0, 0.45],
                [0.0, 0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        ctx.belief.update_grasp_vis_snapshot(
            {
                "algorithm": "anygrasp",
                "target_label": "toy",
                "points_xyz": pts,
                "colors_rgb": cols,
                "grasp_array": gg.grasp_group_array.copy(),
                "t_cam2base": T_c2b,
                "selected_grasp_idx": 0,
                "timestamp": time.time(),
            }
        )
        img_ag1 = ren.render(
            bridge,
            ctx.belief,
            yaw_deg=-35.0,
            pitch_deg=28.0,
            meta_vg={"grasp_algorithm": "anygrasp", "selected_target": "toy"},
            force=True,
        )
        img_ag2 = ren.render(
            bridge,
            ctx.belief,
            yaw_deg=35.0,
            pitch_deg=65.0,
            meta_vg={"grasp_algorithm": "anygrasp", "selected_target": "toy"},
            force=True,
        )
        assert img_ag1.shape == (450, 800, 3)
        assert img_ag2.shape == (450, 800, 3)
        # Orbit camera view rotation visibly changes rendered pixels
        assert float(np.mean(np.abs(img_ag1.astype(np.int16) - img_ag2.astype(np.int16)))) > 3.0

        # 3. Verify NumPy fallback also produces crisp 800x450 BGR frame
        scene_in = ren._build_scene_inputs(bridge, ctx.belief, {"grasp_algorithm": "anygrasp"})
        img_np = ren._render_numpy_fallback(scene_in, yaw_deg=-35.0, pitch_deg=28.0)
        assert img_np.shape == (450, 800, 3)
        assert float(img_np.std()) > 3.0
    finally:
        ren.close()
        bridge.stop()
