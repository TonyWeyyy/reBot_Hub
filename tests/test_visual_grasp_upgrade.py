"""End-to-end tests for Visual Grasp upgrade: config store, HOME-first workflows, strict engines, tactile fallback, Gateway & Agent."""

from __future__ import annotations

import time
import uuid
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from fastapi.testclient import TestClient

from rebot_contracts import (
    ControlMode,
    DetectedObject,
    ExecutionMode,
    GraspCandidate,
    TactileFrame,
    get_hub_root,
    load_profile,
)
from rebot_core import (
    BeliefStore,
    HubRuntimeBridge,
    PluginExecutionContext,
    VramSlotManager,
)
from rebot_core.vision_grasp_config import DEFAULT_VISION_GRASP_CLASSES, VisionGraspConfigStore
from rebot_gateway import ReBotGatewayContext, create_gateway_app
from rebot_grasp_plugins.deep_grasp_estimators import AlgorithmUnavailableError
from rebot_grasp_plugins.grasp_planner import plan_grasp_candidates
from rebot_grasp_plugins.tactile_pick_place import execute_tactile_pick
from rebot_perception_plugins.detector_3d import detect_scene_objects
from rebot_teleop_plugins.jog_controller import teleop_move_ready


def _profile_path() -> Path:
    return get_hub_root() / "configs" / "profiles" / "b601_rs_gemini305_soft_tactile.yaml"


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


def test_vision_grasp_config_store_persistence_and_crud(tmp_path: Path) -> None:
    cfg_path = tmp_path / "vision_grasp_config.json"
    store = VisionGraspConfigStore(cfg_path)
    snap0 = store.snapshot()
    assert snap0["conf_threshold"] == 0.25
    assert snap0["iou_threshold"] == 0.45
    assert snap0["grasp_algorithm"] == "obb"
    assert snap0["use_sidecup"] is True
    assert snap0["classes"] == DEFAULT_VISION_GRASP_CLASSES
    assert len(snap0["classes"]) == 22

    # Clamping & invalid algorithm rejection
    snap1 = store.update(
        {
            "conf_threshold": 2.0,
            "grasp_algorithm": "graspnet",
            "use_sidecup": True,
            "action_mode": "pick_and_place",
            "destination": "bin_a",
        }
    )
    assert snap1["conf_threshold"] == 0.95
    assert snap1["grasp_algorithm"] == "graspnet"
    assert snap1["use_sidecup"] is True
    assert snap1["action_mode"] == "pick_and_place"
    assert snap1["destination"] == "bin_a"

    snap2 = store.update({"conf_threshold": 0.01, "grasp_algorithm": "unknown_algo"})
    assert snap2["conf_threshold"] == 0.05
    assert snap2["grasp_algorithm"] == "graspnet"

    store.add_classes(["Mango", "Cup"])  # "cup" already exists
    assert "mango" in store.snapshot()["classes"]
    assert store.snapshot()["classes"].count("cup") == 1

    store.rename_class("mango", "yellow mango")
    assert "yellow mango" in store.snapshot()["classes"]
    assert "mango" not in store.snapshot()["classes"]

    store.remove_classes(["yellow mango"])
    assert "yellow mango" not in store.snapshot()["classes"]

    # Persistence reload check
    reloaded = VisionGraspConfigStore(cfg_path)
    assert reloaded.snapshot()["grasp_algorithm"] == "graspnet"
    assert reloaded.snapshot()["conf_threshold"] == 0.05

    store.reset_classes()
    assert store.snapshot()["classes"] == DEFAULT_VISION_GRASP_CLASSES

    caps = VisionGraspConfigStore.probe_capabilities()
    assert set(caps.keys()) >= {"yoloe", "obb", "graspnet", "anygrasp"}

    # Observation pose persistence & boundary validation
    assert store.snapshot()["has_observation_pose"] is False
    pose_snap = store.set_observation_pose([0.12, 0.45, 0.58, -0.1, 0.35, 0.05])
    assert pose_snap["has_observation_pose"] is True
    assert pose_snap["observation_pose_rad"] == [0.12, 0.45, 0.58, -0.1, 0.35, 0.05]
    assert len(pose_snap["observation_pose_deg"]) == 6
    reloaded_pose = VisionGraspConfigStore(cfg_path)
    assert reloaded_pose.snapshot()["has_observation_pose"] is True
    assert reloaded_pose.snapshot()["observation_pose_rad"] == [0.12, 0.45, 0.58, -0.1, 0.35, 0.05]
    try:
        store.set_observation_pose([0.0, 0.0, 4.5, 0.0, 0.0, 0.0])
        raise AssertionError("Should reject out-of-range joint angle")
    except ValueError:
        pass
    cleared = store.clear_observation_pose()
    assert cleared["has_observation_pose"] is False
    assert cleared["observation_pose_rad"] is None


def test_belief_store_detection_masks_not_in_snapshot() -> None:
    belief = BeliefStore(robot_id="b601_test")
    mask1 = np.ones((16, 16), dtype=bool)
    mask2 = np.zeros((16, 16), dtype=bool)
    mask2[:4, :4] = True
    belief.update_detection_masks({1: mask1, 2: mask2})
    assert belief.get_detection_mask(1) is not None
    assert int(np.count_nonzero(belief.get_detection_mask(2))) == 16

    obj1 = DetectedObject(obj_id=1, label="cup", confidence=0.88)
    belief.update_detections([obj1])
    assert belief.get_detection_mask(1) is not None
    assert belief.get_detection_mask(2) is None  # Pruned stale ID

    snap = belief.snapshot_dict()
    assert "detection_masks" not in snap
    assert "_detection_masks" not in snap

    belief.clear_detection_masks()
    assert belief.get_all_detection_masks() == {}


def test_detect_scene_objects_threshold_and_classes_mock(tmp_path: Path) -> None:
    cfg = VisionGraspConfigStore(tmp_path / "vg_det.json")
    cfg.update({"conf_threshold": 0.25})
    bridge, ctx = _make_runtime(tmp_path, "det_thr", vision_config_store=cfg)
    try:
        res_low = detect_scene_objects(ctx, {"query": "blue_cup", "conf_threshold": 0.2, "classes": ["cup", "box"], "settle_s": 0.05})
        assert res_low.ok
        assert res_low.data["detector_backend"] == "mock"
        assert res_low.data["conf_threshold"] == 0.2
        assert len(res_low.data["objects"]) >= 1

        res_high = detect_scene_objects(ctx, {"query": "blue_cup", "conf_threshold": 0.94})
        assert res_high.ok
        assert res_high.data["conf_threshold"] == 0.94
        assert len(res_high.data["objects"]) == 0
    finally:
        bridge.stop()


def test_plan_grasp_candidates_strict_engines_and_sidecup(monkeypatch: Any, tmp_path: Path) -> None:
    store = VisionGraspConfigStore(tmp_path / "vg_plan.json")
    store.update({"grasp_algorithm": "graspnet", "use_sidecup": False, "cup_grasp_xyz_offset_m": [0.0, 0.0, 0.0]})
    bridge, ctx = _make_runtime(tmp_path, "plan_strict", vision_config_store=store)
    try:
        # Run mock detect + OBB once to grab an actual B601-RS IK-feasible grasp template
        det = detect_scene_objects(ctx, {"query": "blue_cup", "conf_threshold": 0.2})
        assert det.ok and ctx.belief.detected_objects
        base_plan = plan_grasp_candidates(ctx, {"target": "blue_cup", "algorithm": "obb", "use_sidecup": False})
        assert base_plan.ok and ctx.belief.selected_grasp is not None
        ik_template = ctx.belief.selected_grasp

        def make_cand(layer: str) -> GraspCandidate:
            return ik_template.model_copy(update={"grasp_id": f"{layer}_1", "planner_layer": layer, "score": 0.91})

        calls: list[str] = []

        def fake_obb(obj: DetectedObject, **kwargs: Any) -> list[GraspCandidate]:
            calls.append("obb")
            return [make_cand("obb")]

        def fake_gn(obj: DetectedObject, **kwargs: Any) -> list[GraspCandidate]:
            calls.append("graspnet")
            return [make_cand("graspnet")]

        def fake_ag(obj: DetectedObject, **kwargs: Any) -> list[GraspCandidate]:
            calls.append("anygrasp")
            return [make_cand("anygrasp")]

        monkeypatch.setattr("rebot_grasp_plugins.grasp_planner.estimate_obb_grasps", fake_obb)
        monkeypatch.setattr("rebot_grasp_plugins.grasp_planner.estimate_graspnet_grasps", fake_gn)
        monkeypatch.setattr("rebot_grasp_plugins.grasp_planner.estimate_anygrasp_grasps", fake_ag)

        # 1. Explicit graspnet + use_sidecup=False -> ONLY graspnet called, no sidecup
        res_gn = plan_grasp_candidates(ctx, {"target": "blue_cup", "algorithm": "graspnet", "use_sidecup": False})
        assert res_gn.ok
        assert res_gn.data["algorithm_requested"] == "graspnet"
        assert res_gn.data["algorithm_used"] == "graspnet"
        assert res_gn.data["use_sidecup"] is False
        assert calls == ["graspnet"]

        # Test dispatch with a deterministic candidate. The ordinary mock RGB-D
        # scene need not meet the side-cup depth/shape gates (covered by v218).
        def fake_sidecup(obj, **kwargs):
            calls.append("sidecup")
            return [make_cand("sidecup")]
        monkeypatch.setattr("rebot_grasp_plugins.grasp_planner.estimate_sidecup_grasps", fake_sidecup)
        calls.clear()
        res_sc = plan_grasp_candidates(ctx, {"target": "blue_cup", "algorithm": "obb", "use_sidecup": True})
        assert res_sc.ok
        assert res_sc.data["use_sidecup"] is True
        assert calls == ["sidecup", "obb"]
        assert res_sc.data["raw_candidate_count"] == 2

        # 3. Strict failure: AnyGrasp unavailable must NOT silently fall back to OBB
        def fail_ag(obj: DetectedObject, **kwargs: Any) -> list[GraspCandidate]:
            raise AlgorithmUnavailableError("AnyGrasp License invalid")

        monkeypatch.setattr("rebot_grasp_plugins.grasp_planner.estimate_anygrasp_grasps", fail_ag)
        res_ag_fail = plan_grasp_candidates(ctx, {"target": "blue_cup", "algorithm": "anygrasp"})
        assert not res_ag_fail.ok
        assert res_ag_fail.data["algorithm_requested"] == "anygrasp"
        assert "License" in res_ag_fail.error or "License" in res_ag_fail.summary
    finally:
        bridge.stop()


def test_execute_tactile_pick_offline_gentle_fallback(monkeypatch: Any, tmp_path: Path) -> None:
    bridge, ctx = _make_runtime(tmp_path, "tac_fb")
    try:
        detect_scene_objects(ctx, {"query": "blue_cup", "conf_threshold": 0.2})
        p = plan_grasp_candidates(ctx, {"target": "blue_cup", "algorithm": "obb", "use_sidecup": True})
        assert p.ok and ctx.belief.selected_grasp is not None
        reachable_grasp = ctx.belief.selected_grasp
        monkeypatch.setattr(bridge, "mock_sensors", False)
        monkeypatch.setattr(bridge, "read_tactile", lambda: TactileFrame(sensor_ok=False))

        ctx.belief.update_detections(
            [
                DetectedObject(
                    obj_id=1,
                    label="strawberry",
                    confidence=0.9,
                    position_base_m=(0.25, 0.06, 0.055),
                    fragility_hint="L1_ultra_fragile",
                )
            ]
        )
        ctx.belief.update_grasps([reachable_grasp], reachable_grasp)
        res_l1 = execute_tactile_pick(ctx, {"target": "strawberry", "force_tier": "L1_ultra_fragile"})
        assert res_l1.ok
        assert res_l1.data["tactile_fallback_used"] is True
        assert res_l1.data["fallback_torque_limit_nm"] == 0.8
        assert not res_l1.data["tactile_warning"]  # Factory jaw has no tactile device to go offline.

        ctx.belief.update_detections(
            [
                DetectedObject(
                    obj_id=2,
                    label="paper_cup",
                    confidence=0.9,
                    position_base_m=(0.25, 0.06, 0.055),
                    fragility_hint="L2_fragile",
                )
            ]
        )
        ctx.belief.update_grasps([reachable_grasp], reachable_grasp)
        res_l2 = execute_tactile_pick(ctx, {"target": "paper_cup", "force_tier": "L2_fragile"})
        assert res_l2.ok
        assert res_l2.data["tactile_fallback_used"] is True
        assert res_l2.data["fallback_torque_limit_nm"] == 1.2
    finally:
        bridge.stop()


def test_teleop_move_ready_and_all_four_skills_home_first(tmp_path: Path) -> None:
    cfg = VisionGraspConfigStore(tmp_path / "vg_obs.json")
    obs_q = [0.22, 0.48, 0.62, 0.05, 0.41, -0.12]
    cfg.set_observation_pose(obs_q)
    bridge, ctx = _make_runtime(tmp_path, "obs_ready", vision_config_store=cfg)
    try:
        orig_home = list(ctx.profile.primary_robot().home_joints_rad)
        mv_obs = teleop_move_ready(ctx, {"use_vision_obs_pose": True, "settle_s": 0.1})
        assert mv_obs.ok
        assert mv_obs.data["pose_source"] == "vision_observation_pose"
        assert np.allclose(mv_obs.data["q_ready_rad"], obs_q, atol=1e-4)
        assert list(ctx.profile.primary_robot().home_joints_rad) == orig_home

        mv_home = teleop_move_ready(ctx, {"settle_s": 0.05})
        assert mv_home.ok
        assert mv_home.data["pose_source"] == "profile_home"
    finally:
        bridge.stop()

    skills_root = get_hub_root() / "skills"
    for sk_name in (
        "pick_and_place_tactile",
        "open_vocab_pick_and_place",
        "fragile_gentle_pick_place",
        "tabletop_bin_sorting",
    ):
        wf = yaml.safe_load((skills_root / sk_name / "workflow.yaml").read_text(encoding="utf-8"))
        nodes = wf["nodes"]
        assert len(nodes) >= 5, f"{sk_name} missing observe-first nodes"
        assert nodes[0]["id"] == "open_jaw" and nodes[0]["plugin"] == "teleop.gripper_set"
        assert nodes[0]["params"]["action"] == "open"
        assert nodes[1]["id"] == nodes[0]["next"] and nodes[1]["plugin"] == "teleop.move_ready"
        assert nodes[1]["params"].get("use_vision_obs_pose") is True
        assert float(nodes[1]["params"].get("settle_s", 0.0)) > 0.0
        if sk_name=="tabletop_bin_sorting":
            assert nodes[2]["plugin"]=="sorting.plan_batch" and nodes[2]["params"]["rescan"]
            continue
        assert (
            nodes[2]["id"].startswith("detect") or nodes[2]["id"].startswith("scan")
        ) and nodes[2]["plugin"] in (
            "perception.detect_scene",
            "perception.detect_open_vocab",
        )


def test_gateway_vision_grasp_endpoints_and_state(tmp_path: Path, monkeypatch: Any) -> None:
    ctx = _make_gateway_ctx(tmp_path, monkeypatch, "t_gw_vg")
    ctx.start()
    app = create_gateway_app(ctx)
    try:
        with TestClient(app) as client:
            # Allow mock camera publisher a moment to publish initial SHM frame
            time.sleep(0.25)
            orig_home = list(ctx.profile.primary_robot().home_joints_rad)
            st = client.get("/api/state")
            assert st.status_code == 200
            state_json = st.json()
            assert "vision_grasp_session" in state_json
            assert state_json["vision_grasp_session"]["config"]["grasp_algorithm"] == "obb"
            assert state_json["vision_grasp_session"]["has_observation_pose"] is False

            r_sess = client.get("/api/vision_grasp/session")
            assert r_sess.status_code == 200
            assert r_sess.json()["vision_grasp_session"]["config"]["conf_threshold"] == 0.25

            # Calling move_and_detect / execute before recording observation pose must NOT fall back to HOME
            r_missing = client.post("/api/vision_grasp/pose/move_and_detect", json={"execution_mode": "SIM_RUN"})
            assert r_missing.status_code == 200
            assert r_missing.json()["ok"] is False
            assert r_missing.json()["error"] == "observation_pose_not_set"
            assert r_missing.json()["needs_pose_setup"] is True

            r_cfg = client.post(
                "/api/vision_grasp/config",
                json={
                    "conf_threshold": 0.42,
                    "grasp_algorithm": "obb",
                    "use_sidecup": True,
                    "add_classes": ["mango"],
                    "trigger_redetect": True,
                },
            )
            assert r_cfg.status_code == 200
            vg = r_cfg.json()["vision_grasp_session"]
            assert vg["config"]["conf_threshold"] == 0.42
            assert vg["config"]["use_sidecup"] is True
            assert "mango" in vg["config"]["classes"]

            # 1. Enter gravity-comp FREE_TEACH drag
            r_drag = client.post("/api/vision_grasp/pose/enter_drag")
            assert r_drag.status_code == 200
            drag_sess = r_drag.json()["vision_grasp_session"]
            assert drag_sess["pose_drag_active"] is True
            assert drag_sess["stage"] == "teaching_pose"
            sf_drag = ctx.bridge.get_safety_status()
            assert sf_drag.active_mode == ControlMode.FREE_TEACH
            assert sf_drag.active_lease is not None
            assert sf_drag.active_lease.holder == "vision_grasp_pose"

            # 2. Record dragged pose & auto-detect (locks FREE_TEACH first)
            dragged_q = [0.18, 0.52, 0.64, 0.02, 0.42, -0.05]
            r_rec = client.post(
                "/api/vision_grasp/pose/record_and_detect",
                json={"execution_mode": "SIM_RUN", "auto_detect": True, "q_rad": dragged_q},
            )
            assert r_rec.status_code == 200
            rec_json = r_rec.json()
            assert rec_json["ok"] is True
            assert rec_json["observation_pose_rad"] == dragged_q
            assert rec_json["vision_grasp_session"]["pose_drag_active"] is False
            assert rec_json["vision_grasp_session"]["has_observation_pose"] is True
            assert rec_json["vision_grasp_session"]["at_observe_pose"] is True
            assert ctx.bridge.get_safety_status().active_mode != ControlMode.FREE_TEACH
            assert list(ctx.profile.primary_robot().home_joints_rad) == orig_home
            assert len(rec_json["objects"]) >= 1

            # 3. Subsequent move_and_detect returns to saved pose & detects
            r_mv = client.post(
                "/api/vision_grasp/pose/move_and_detect",
                json={"execution_mode": "SIM_RUN", "detect": True},
            )
            assert r_mv.status_code == 200
            mv_json = r_mv.json()
            assert mv_json["ok"] is True
            assert mv_json["vision_grasp_session"]["at_observe_pose"] is True
            assert len(mv_json["objects"]) >= 1

            # 4. Execute grasp & test auto-release of vision_grasp_pose FREE_TEACH before motion
            r_drag2 = client.post("/api/vision_grasp/pose/enter_drag")
            assert r_drag2.status_code == 200
            assert ctx.release_interactive_gravity_if_active("test_pre_motion") is True
            assert ctx.bridge.get_safety_status().active_mode != ControlMode.FREE_TEACH

            r_exec = client.post(
                "/api/vision_grasp/execute",
                json={"move_to_observe_first": False, "execution_mode": "SIM_RUN"},
            )
            assert r_exec.status_code == 200
            exec_json = r_exec.json()
            assert exec_json["ok"] is True
            assert exec_json["pick"]["algorithm_used"] in ("obb", "sidecup")
    finally:
        ctx.stop()


def test_agent_visual_grasp_tools_and_offline_nlp(tmp_path: Path, monkeypatch: Any) -> None:
    ctx = _make_gateway_ctx(tmp_path, monkeypatch, "t_ag_vg")
    ctx.start()
    try:
        # 1. open_visual_grasp_wizard without saved pose asks user to drag-teach (does NOT move arm)
        wiz = ctx.agent.tool_registry.execute(
            "open_visual_grasp_wizard",
            {"pose_choice": "ask"},
            execution_mode=ExecutionMode.SIM_RUN,
        )
        assert wiz.ok
        assert wiz.card is not None
        assert wiz.card.card_type == "VisualGraspCard"
        assert wiz.data.get("open_panel") == "monitor"
        assert wiz.data.get("has_observation_pose") is False
        assert "grasp_pose_enter_drag" in wiz.card.actions

        # 2. configure_visual_grasp tool normalizes Chinese class names
        cfg_res = ctx.agent.tool_registry.execute(
            "configure_visual_grasp",
            {
                "conf_threshold": 0.35,
                "grasp_algorithm": "graspnet",
                "use_sidecup": True,
                "add_classes": ["瓶子", "充电宝", "mango"],
                "trigger_redetect": False,
            },
            execution_mode=ExecutionMode.SIM_RUN,
        )
        assert cfg_res.ok
        classes = ctx.vision_grasp_config.snapshot()["classes"]
        assert "bottle" in classes
        assert "power bank" in classes
        assert "mango" in classes
        assert ctx.vision_grasp_config.snapshot()["conf_threshold"] == 0.35
        assert ctx.vision_grasp_config.snapshot()["grasp_algorithm"] == "graspnet"

        # 3. Offline heuristic routing (force offline router)
        monkeypatch.setattr(ctx.agent.llm_router, "has_live_llm", lambda: False)

        # First open -> asks user to drag & record pose
        turn_wiz1 = ctx.agent.handle_chat("我想做视觉抓取", execution_mode=ExecutionMode.SIM_RUN)
        assert turn_wiz1.approval_card is not None
        assert turn_wiz1.approval_card.card_type == "VisualGraspCard"
        assert turn_wiz1.extra.get("open_panel") == "monitor"
        assert "自由拖动" in turn_wiz1.reply

        # User says start dragging -> enters FREE_TEACH
        turn_drag = ctx.agent.handle_chat("开始拖动", execution_mode=ExecutionMode.SIM_RUN)
        assert ctx.get_vision_grasp_session()["pose_drag_active"] is True
        assert ctx.bridge.get_safety_status().active_mode == ControlMode.FREE_TEACH

        # User finishes dragging -> locks joint, records pose, runs detection
        turn_rec = ctx.agent.handle_chat("拖好了", execution_mode=ExecutionMode.SIM_RUN)
        assert ctx.get_vision_grasp_session()["pose_drag_active"] is False
        assert ctx.vision_grasp_config.snapshot()["has_observation_pose"] is True
        assert "默认" in turn_rec.reply

        # Subsequent open -> presents saved pose & asks to reuse or teach a new one
        turn_wiz2 = ctx.agent.handle_chat("启动视觉抓取", execution_mode=ExecutionMode.SIM_RUN)
        assert turn_wiz2.approval_card is not None
        assert "grasp_use_default_pose_detect" in turn_wiz2.approval_card.actions
        assert "沿用" in turn_wiz2.reply and "重新" in turn_wiz2.reply

        # User chooses reuse default -> moves to saved pose & detects
        turn_reuse = ctx.agent.handle_chat("沿用默认位姿抓杯子", execution_mode=ExecutionMode.SIM_RUN)
        assert ctx.get_vision_grasp_session()["at_observe_pose"] is True
        assert turn_reuse.extra.get("open_panel") == "monitor"

        # User asks to re-teach new pose, then cancels without erasing saved pose
        saved_before_cancel = list(ctx.vision_grasp_config.snapshot()["observation_pose_rad"])
        turn_redrag = ctx.agent.handle_chat("重新拖动设定位姿", execution_mode=ExecutionMode.SIM_RUN)
        assert ctx.get_vision_grasp_session()["pose_drag_active"] is True
        assert turn_redrag.approval_card is not None
        turn_cancel = ctx.agent.handle_chat("取消拖动", execution_mode=ExecutionMode.SIM_RUN)
        assert ctx.get_vision_grasp_session()["pose_drag_active"] is False
        assert ctx.vision_grasp_config.snapshot()["observation_pose_rad"] == saved_before_cancel

        # Threshold / Algorithm / Class updates continue to work cleanly
        turn_thresh = ctx.agent.handle_chat("把视觉识别阈值调成0.48", execution_mode=ExecutionMode.SIM_RUN)
        assert "0.48" in turn_thresh.reply
        assert ctx.vision_grasp_config.snapshot()["conf_threshold"] == 0.48

        turn_alg = ctx.agent.handle_chat("抓取算法切换到 anygrasp", execution_mode=ExecutionMode.SIM_RUN)
        assert "anygrasp" in turn_alg.reply.lower()
        assert ctx.vision_grasp_config.snapshot()["grasp_algorithm"] == "anygrasp"

        turn_cls = ctx.agent.handle_chat("添加检测类别 咖啡杯,剪刀", execution_mode=ExecutionMode.SIM_RUN)
        assert "coffee cup" in ctx.vision_grasp_config.snapshot()["classes"] or "cup" in ctx.vision_grasp_config.snapshot()["classes"]
        assert "scissors" in ctx.vision_grasp_config.snapshot()["classes"]

        # Speed tier commands + corrupted target/place parsing
        turn_spd = ctx.agent.handle_chat("把抓取速度调到高效", execution_mode=ExecutionMode.SIM_RUN)
        assert ctx.vision_grasp_config.snapshot()["motion_speed"] == "fast"
        assert "fast" in turn_spd.reply.lower() or "高效" in turn_spd.reply

        # Manage_visual_grasp_pose(execute_grasp) never crashes on error= kwarg even when failing
        monkeypatch.setattr(
            ctx,
            "vision_grasp_execute",
            lambda *_a, **_kw: {
                "ok": False,
                "error": "no_target_object",
                "summary": "No target object",
                "vision_grasp_session": ctx.get_vision_grasp_session(),
            },
        )
        res_fail = ctx.agent.tool_registry.execute(
            "manage_visual_grasp_pose",
            {"action": "execute_grasp", "target": "nonexistent"},
            execution_mode=ExecutionMode.SIM_RUN,
        )
        assert res_fail.ok is False
        assert res_fail.data.get("error") == "no_target_object"
        assert "unexpected keyword" not in res_fail.summary
    finally:
        ctx.stop()
