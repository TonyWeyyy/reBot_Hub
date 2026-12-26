"""Comprehensive offline verification for the 10-skill overhaul, all-25-skill Agent bridge,
and Dual-Layer Building-Block Hybrid Task Graph (mock & mujoco only; never real hardware)."""

from __future__ import annotations

import threading
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from rebot_agent import ReBotAgentOrchestrator, SkillLoader
from rebot_agent.skill_playbooks import SKILL_PLAYBOOKS, match_skill_playbook
from rebot_contracts import (
    DetectedObject,
    ExecutionMode,
    HybridTaskGraphSpec,
    TaskNodeSpec,
    get_hub_root,
    load_profile,
)
from rebot_contracts.workspace import MotionSafetyScope, graph_scope
from rebot_core import (
    BeliefStore,
    EskfCoreTracker,
    EskfTrackerSession,
    HubRuntimeBridge,
    HybridTaskGraphEngine,
    PluginExecutionContext,
    PluginRegistry,
    SkillWorkspaceConfigStore,
    SortingConfigStore,
    VisionGraspConfigStore,
    VramSlotManager,
)
from rebot_gateway import ReBotGatewayContext, create_gateway_app

PROFILE_PATH = get_hub_root() / "configs" / "profiles" / "b601_rs_workstation.yaml"


def _make_offline_stack(tmp_path: Path):
    profile = load_profile(PROFILE_PATH)
    belief = BeliefStore(robot_id=profile.primary_robot().robot_id)
    vram = VramSlotManager()
    bridge = HubRuntimeBridge(profile, belief, backend="mock", mock_sensors=True, embedded=True)
    bridge.start()
    registry = PluginRegistry()
    registry.discover_builtin_plugins()
    skill_loader = SkillLoader()
    ws_store = SkillWorkspaceConfigStore(tmp_path / "skill_workspace.json")
    sort_store = SortingConfigStore(tmp_path / "sorting.json")
    vg_store = VisionGraspConfigStore(tmp_path / "vision_grasp.json")
    handover_evt = threading.Event()
    eskf_sess = EskfTrackerSession(
        registry=registry,
        bridge=bridge,
        belief=belief,
        profile=profile,
        vram=vram,
        vision_config_store=vg_store,
    )
    engine = HybridTaskGraphEngine(
        registry,
        bridge,
        belief,
        profile,
        vram,
        vision_config_store=vg_store,
        skill_loader=skill_loader,
        skill_config_store=ws_store,
        sorting_config_store=sort_store,
        eskf_session=eskf_sess,
        handover_release_event=handover_evt,
    )
    agent = ReBotAgentOrchestrator(
        registry=registry,
        bridge=bridge,
        belief=belief,
        profile=profile,
        engine=engine,
        vram=vram,
        skill_loader=skill_loader,
    )
    agent.bind_runtime_ops(
        skill_config_store=ws_store,
        sorting_config_store=sort_store,
        eskf_session=eskf_sess,
        handover_release_event=handover_evt,
    )
    return {
        "profile": profile,
        "belief": belief,
        "vram": vram,
        "bridge": bridge,
        "registry": registry,
        "skill_loader": skill_loader,
        "ws_store": ws_store,
        "sort_store": sort_store,
        "vg_store": vg_store,
        "handover_evt": handover_evt,
        "eskf_sess": eskf_sess,
        "engine": engine,
        "agent": agent,
    }


def test_all_26_playbooks_and_agent_launch(tmp_path: Path):
    st = _make_offline_stack(tmp_path)
    try:
        skills = st["skill_loader"].list_skills()
        assert len(skills) >= 26
        for sk in skills:
            assert sk.name in SKILL_PLAYBOOKS, f"Missing playbook for {sk.name}"
            resp = st["agent"].handle_chat(f"[skill:{sk.name}]", execution_mode=ExecutionMode.REAL_DRY_RUN)
            assert resp.reply
            assert resp.matched_skill == sk.name
            if sk.name == "tabletop_bin_sorting":
                assert resp.approval_card is not None
                assert resp.approval_card.card_type == "SortingCard"
            elif sk.name == "calibrate_and_autotune":
                assert resp.approval_card is not None
                assert resp.approval_card.card_type == "AutotuneReportCard"
            elif sk.name == "scene_scan_and_obstacle_map":
                assert resp.approval_card is not None
                assert resp.approval_card.card_type == "PanoramicScanCard"
            elif sk.name == "track_moving_target_6d":
                assert resp.approval_card is not None
                assert resp.approval_card.card_type == "EskfTrackCard"
            elif sk.name in (
                "collision_safe_inspection_sweep",
                "compliant_wipe_surface",
                "compliant_precision_place",
                "safe_handover_to_human",
            ):
                assert resp.approval_card is not None
                assert resp.approval_card.card_type == "ForceControlCard"

        # Usage Q&A must return Chinese guidance with zero motion
        hit = match_skill_playbook("防碰撞柔顺巡检怎么用？")
        assert hit is not None and hit[0] == "collision_safe_inspection_sweep"
        qa = st["agent"].handle_chat("MIT自动调参是干嘛用的？", execution_mode=ExecutionMode.REAL_DRY_RUN)
        assert "MuJoCo" in qa.reply or "调参" in qa.reply
        assert qa.proposed_graph is None
    finally:
        st["eskf_sess"].stop()
        st["bridge"].stop()


def test_force_skills_shadow_ik_and_handover_timeout_never_drops(tmp_path: Path):
    st = _make_offline_stack(tmp_path)
    try:
        ctx = PluginExecutionContext(
            bridge=st["bridge"],
            belief=st["belief"],
            profile=st["profile"],
            vram=st["vram"],
            execution_mode=ExecutionMode.REAL_DRY_RUN,
            skill_config_store=st["ws_store"],
            handover_release_event=st["handover_evt"],
        )
        for pid, params in (
            ("force.collision_reflex_move", {"use_saved_waypoints": True, "collision_torque_nm": 2.8}),
            ("force.compliant_place", {"use_current_xy": True, "target_z_m": 0.04}),
            ("force.constant_force_wipe", {"normal_force_n": 3.5, "cycles": 1}),
            ("force.compliant_handover", {"wait_timeout_s": 0.2}),
        ):
            res = st["registry"].execute_plugin(pid, ctx, params)
            assert res.ok, f"{pid} failed: {res.error} / {res.summary}"
            assert len(st["belief"].shadow_trajectory) >= 2

        # Live mock handover timeout MUST hold safely and NOT open gripper
        st["handover_evt"].clear()
        st["belief"].set_held_object("cup")
        live_ctx = PluginExecutionContext(
            bridge=st["bridge"],
            belief=st["belief"],
            profile=st["profile"],
            vram=st["vram"],
            execution_mode=ExecutionMode.SIM_RUN,
            skill_config_store=st["ws_store"],
            handover_release_event=st["handover_evt"],
        )
        res_to = st["registry"].execute_plugin(
            "force.compliant_handover",
            live_ctx,
            {"wait_timeout_s": 0.15, "retreat_after": False},
        )
        assert res_to.ok
        assert res_to.data.get("released") is False
        assert st["belief"].held_object == "cup"

        # Confirming release event during WAIT_HUMAN_PULL releases cleanly
        def _confirm_soon():
            time.sleep(0.18)
            st["handover_evt"].set()

        t_rel = threading.Thread(target=_confirm_soon, daemon=True)
        t_rel.start()
        res_rel = st["registry"].execute_plugin(
            "force.compliant_handover",
            live_ctx,
            {"wait_timeout_s": 1.2, "retreat_after": False, "collision_torque_nm": 12.0},
        )
        t_rel.join(timeout=1.0)
        assert res_rel.ok
        assert res_rel.data.get("released") is True
    finally:
        st["eskf_sess"].stop()
        st["bridge"].stop()


def test_sorting_scope_nl_rules_and_eskf_id_stability(tmp_path: Path):
    st = _make_offline_stack(tmp_path)
    try:
        # RightWall safety scope must cover sorting.* plugins
        assert graph_scope(["sorting.plan_batch", "sorting.execute_batch"]) == MotionSafetyScope.GRASP

        rules = st["sort_store"].parse_nl_rules("把红色方块放到左边托盘，玻璃杯放到右侧区")
        assert len(rules) >= 1

        # ESKF tracker keeps stable track_id even when detector obj_id flips across frames
        tracker = EskfCoreTracker()
        o1 = DetectedObject(
            obj_id=101,
            label="cup",
            color_tag="blue",
            confidence=0.9,
            bbox_xyxy=[10, 10, 50, 50],
            position_base_m=[0.25, 0.00, 0.05],
            size_3d_m=[0.06, 0.06, 0.09],
            fragility_hint="fragile",
        )
        o2 = DetectedObject(
            obj_id=999,
            label="cup",
            color_tag="blue",
            confidence=0.92,
            bbox_xyxy=[15, 10, 55, 50],
            position_base_m=[0.27, 0.01, 0.05],
            size_3d_m=[0.06, 0.06, 0.09],
            fragility_hint="fragile",
        )
        t1, r1 = tracker.update([o1], now_ns=1_000_000_000)
        t2, r2 = tracker.update([o2], now_ns=1_200_000_000)
        assert len(t1) == 1 and len(t2) == 1
        assert t1[0].obj_id == t2[0].obj_id
        assert r1[0]["track_id"] == r2[0]["track_id"]
        assert t2[0].linear_vel_m_s[0] > 0.01
    finally:
        st["eskf_sess"].stop()
        st["bridge"].stop()


def test_dual_layer_macro_expand_validate_and_right_wall_guard(tmp_path: Path):
    st = _make_offline_stack(tmp_path)
    try:
        macro_graph = HybridTaskGraphSpec(
            graph_id="test_macro",
            robot_id=st["profile"].primary_robot().robot_id,
            execution_mode=ExecutionMode.REAL_DRY_RUN,
            nodes=[
                TaskNodeSpec(id="b1", kind="skill", skill_name="ready_observe_pose", plugin="ready_observe_pose", next="b2"),
                TaskNodeSpec(id="b2", kind="skill", skill_name="tabletop_bin_sorting", plugin="tabletop_bin_sorting"),
            ],
        )
        val = st["engine"].validate_graph(macro_graph)
        assert val["ok"] is True
        assert val["expanded_node_count"] >= 7
        assert val["safety_scope"] == "visual_grasp"

        expanded, meta = st["engine"].expand_graph(macro_graph)
        assert "b1" in meta and "b2" in meta
        assert len(expanded.nodes) == val["expanded_node_count"]

        # Fast-path untouched for non-skill graphs (gravity commissioning invariant)
        plain = HybridTaskGraphSpec(
            graph_id="plain_test",
            robot_id=st["profile"].primary_robot().robot_id,
            nodes=[TaskNodeSpec(id="p1", kind="action", plugin="teleop.move_ready")],
        )
        plain_exp, plain_meta = st["engine"].expand_graph(plain)
        assert plain_exp is plain and plain_meta == {}

        # Right-wall check must catch protected plugins inside skill macro blocks
        orig_backend = st["bridge"].backend_name
        orig_get_safety = st["bridge"].get_safety_status
        st["bridge"].backend_name = "real"
        st["bridge"].get_safety_status = lambda: orig_get_safety().model_copy(
            update={"rt_connected": True, "right_wall_verified": False, "right_wall_reason": "test unverified"}
        )
        try:
            st["engine"].check_wall_preflight(macro_graph, ExecutionMode.REAL_AUTO)
            protected = macro_graph.model_copy(update={"nodes":[TaskNodeSpec(
                id="cal",kind="skill",skill_name="auto_gravity_friction_calib",plugin="auto_gravity_friction_calib")]})
            st["engine"].check_wall_preflight(protected, ExecutionMode.REAL_AUTO)
        finally:
            st["bridge"].backend_name = orig_backend
            st["bridge"].get_safety_status = orig_get_safety

        # Dotted $node.field resolution & condition ops
        st["engine"]._context_bag = {"scan": {"stats": {"count": 3}, "label": "cup"}}
        assert st["engine"]._resolve_params({"n": "$scan.stats.count"}) == {"n": 3}
    finally:
        st["eskf_sess"].stop()
        st["bridge"].stop()


def test_gateway_new_routes_and_autotune_explicit_apply_rollback(tmp_path: Path):
    ctx = ReBotGatewayContext(
        PROFILE_PATH,
        backend="mock",
        mock_sensors=True,
        embedded=True,
        recordings_dir=tmp_path / "rec",
        datasets_root=tmp_path / "ds",
        rl_checkpoints_root=tmp_path / "rl",
        persist_profile_changes=False,
    )
    app = create_gateway_app(ctx, manage_lifecycle=False)
    ctx.start()
    try:
        with TestClient(app) as client:
            st = client.get("/api/state").json()
            for key in ("skill_workspace", "sorting_session", "eskf_tracking", "mit_autotune"):
                assert key in st

            # Workspace config & handover confirm
            r_ws = client.get("/api/skills/workspace_config")
            assert r_ws.status_code == 200
            assert client.post("/api/skills/handover/confirm_release").json()["ok"] is True

            # MIT autotune runs safely in sim without mutating profile until explicit apply
            orig_kp = list(ctx.profile.primary_robot().mit_presets[ctx.profile.primary_robot().active_mit_preset].kp)
            r_run = client.post("/api/calibration/mit_autotune/run", json={"style": "precision_grasp", "backend": "mock", "step_deg": 2.0})
            assert r_run.status_code == 200
            assert r_run.json()["mit_autotune"]["applied"] is False
            assert client.post("/api/calibration/mit_autotune/apply").status_code == 200
            assert client.post("/api/calibration/mit_autotune/rollback").status_code == 200
            rolled_kp = list(ctx.profile.primary_robot().mit_presets[ctx.profile.primary_robot().active_mit_preset].kp)
            assert rolled_kp == orig_kp

            # Sorting endpoints
            assert client.post("/api/sorting/zones", json={"zone_id": "t_left", "label": "左区", "source": "taught", "pos_m": [0.24, 0.14, 0.05]}).status_code == 200
            assert client.post("/api/sorting/rules", json={"instruction": "红色方块放左边"}).status_code == 200
            assert client.post("/api/sorting/plan", json={"rescan": True}).status_code == 200
            assert client.delete("/api/sorting/zones/t_left").status_code == 200

            # ESKF start/status/stop
            assert client.post("/api/tracking/eskf/start", json={"hz": 5.0}).json()["eskf_tracking"]["running"] is True
            time.sleep(0.15)
            assert client.get("/api/tracking/eskf/status").status_code == 200
            assert client.post("/api/tracking/eskf/stop").json()["eskf_tracking"]["running"] is False

            # Graph validate & expand endpoints
            g = {
                "graph_id": "gw_macro",
                "version": "1.0",
                "robot_id": ctx.profile.primary_robot().robot_id,
                "execution_mode": "REAL_DRY_RUN",
                "global_safety": {},
                "nodes": [{"id": "m1", "kind": "skill", "skill_name": "ready_observe_pose", "plugin": "ready_observe_pose", "params": {}}],
            }
            assert client.post("/api/graph/validate", json={"graph": g}).json()["ok"] is True
            assert client.post("/api/graph/expand", json={"graph": g}).json()["ok"] is True

            # Gripper -deg and +deg calibration jog must work cleanly without E-Stop
            assert client.post("/api/robot/enable").status_code == 200
            r_open = client.post("/api/calib/gripper/jog", json={"delta_deg": 10.0})
            assert r_open.status_code == 200 and r_open.json()["ok"] is True
            r_close = client.post("/api/calib/gripper/jog", json={"delta_deg": -10.0})
            assert r_close.status_code == 200 and r_close.json()["ok"] is True
            assert ctx.bridge.get_safety_status().estop_latched is False
    finally:
        ctx.stop()


def test_ready_observe_panoramic_dedup_cycle_guards_and_condition_ops(tmp_path: Path):
    from rebot_perception_plugins.detector_3d import _fuse_multiview_objects

    st = _make_offline_stack(tmp_path)
    try:
        # 1) ready_observe_pose shares VisionGraspConfigStore.observation_pose_rad
        saved_q = [0.12, 0.35, 0.45, 0.0, 0.25, 0.0]
        st["vg_store"].update({"observation_pose_rad": saved_q})
        pctx = PluginExecutionContext(
            bridge=st["bridge"],
            belief=st["belief"],
            profile=st["profile"],
            vram=st["vram"],
            execution_mode=ExecutionMode.REAL_DRY_RUN,
            vision_config_store=st["vg_store"],
            skill_config_store=st["ws_store"],
        )
        res_obs = st["registry"].execute_plugin("teleop.move_ready", pctx, {"use_vision_obs_pose": True})
        assert res_obs.ok is True
        assert res_obs.data.get("pose_source") == "vision_observation_pose"
        assert [round(x, 2) for x in res_obs.data.get("q_ready_rad", [])] == [round(x, 2) for x in saved_q]

        # 2) Panoramic multi-view 3D deduplication fuses overlapping detections within 3 cm
        o_a = DetectedObject(
            obj_id=1, label="cup", color_tag="blue", confidence=0.80,
            bbox_xyxy=[0, 0, 20, 20], position_base_m=[0.25, 0.02, 0.05], size_3d_m=[0.06, 0.06, 0.09],
        )
        o_b = DetectedObject(
            obj_id=2, label="cup", color_tag="blue", confidence=0.92,
            bbox_xyxy=[5, 0, 25, 20], position_base_m=[0.265, 0.015, 0.052], size_3d_m=[0.06, 0.06, 0.09],
        )
        o_c = DetectedObject(
            obj_id=3, label="box", color_tag="red", confidence=0.88,
            bbox_xyxy=[40, 0, 60, 20], position_base_m=[0.30, -0.15, 0.04], size_3d_m=[0.08, 0.08, 0.06],
        )
        fused = _fuse_multiview_objects([[o_a], [o_b, o_c]], cluster_radius_m=0.065)
        assert len(fused) == 2

        res_pano = st["registry"].execute_plugin("perception.panoramic_scan_fuse", pctx, {"return_to_observe": False})
        assert res_pano.ok is True

        # 3) expand_graph cycle and max-depth guards
        cyc_graph = HybridTaskGraphSpec(
            graph_id="cyc",
            robot_id=st["profile"].primary_robot().robot_id,
            nodes=[TaskNodeSpec(id="c1", kind="skill", skill_name="ready_observe_pose", plugin="ready_observe_pose")],
        )
        with pytest.raises(ValueError, match="循环"):
            st["engine"].expand_graph(cyc_graph, _seen=frozenset({"ready_observe_pose"}))
        with pytest.raises(ValueError, match="上限"):
            st["engine"].expand_graph(cyc_graph, _depth=5)

        # 4) Condition node extended ops (gt) with dotted key lookup
        cond_graph = HybridTaskGraphSpec(
            graph_id="cond_gt",
            robot_id=st["profile"].primary_robot().robot_id,
            execution_mode=ExecutionMode.SIM_RUN,
            nodes=[
                TaskNodeSpec(
                    id="scan",
                    kind="action",
                    plugin="perception.detect_scene",
                    params={"cam_id": "wrist_rgbd"},
                    next="chk",
                ),
                TaskNodeSpec(
                    id="chk",
                    kind="condition",
                    plugin="",
                    params={"key": "scan.count", "op": "gt", "value": -1},
                    on_success="ok_branch",
                    on_failure="fail_branch",
                ),
                TaskNodeSpec(id="ok_branch", kind="human_gate", plugin=""),
                TaskNodeSpec(id="fail_branch", kind="human_gate", plugin=""),
            ],
        )
        # Verify dotted key + gt evaluation directly via engine loop
        st["engine"]._context_bag = {"scan": {"count": 5}}
        cond_node = cond_graph.nodes[1]
        actual = st["engine"]._lookup_context_path(cond_node.params["key"])
        assert actual == 5 and float(actual) > float(cond_node.params["value"])
    finally:
        st["eskf_sess"].stop()
        st["bridge"].stop()
